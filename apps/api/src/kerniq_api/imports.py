"""Background imports into a project: Hugging Face, Kaggle, any file URL, SQL databases and S3.

Hugging Face, Kaggle and URL downloads are network- and disk-bound, so they run as asyncio tasks in the
API. SQL queries and S3 reads run on the classic worker (see fetchers), which has the drivers.
An import can repeat on a schedule; each run adds a new version of the same dataset.
"""

import asyncio
import ipaddress
import logging
import os
import re
import shutil
import socket
import tempfile
import uuid
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx
import pyarrow.parquet as pq
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import func, select, update

from kerniq_api import db as dbmod
from kerniq_api import hub, jobs, profiling, secretbox, storage
from kerniq_api.config import get_settings
from kerniq_api.models import (
    Dataset,
    DatasetFormat,
    DatasetImport,
    DatasetVersion,
    ImportSource,
    JobStatus,
)

log = logging.getLogger("kerniq.imports")
_tasks: set[asyncio.Task] = set()

HF_URL = re.compile(r"huggingface\.co/datasets/([\w.-]+/[\w.-]+|[\w.-]+)")
KAGGLE_URL = re.compile(r"kaggle\.com/datasets/([\w.-]+/[\w.-]+)")
HANDLE = re.compile(r"^[\w.-]+(/[\w.-]+)?$")


class ImportError_(ValueError):
    pass


def normalize_ref(source: ImportSource, ref: str) -> str:
    """Accept a repo id/handle or a full URL."""
    ref = ref.strip()
    if source == ImportSource.url:
        u = urlparse(ref)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ImportError_("Give a full http:// or https:// link to a file")
        return ref
    if source == ImportSource.s3:
        u = urlparse(ref)
        if u.scheme != "s3" or not u.netloc or not u.path.strip("/"):
            raise ImportError_("Give the file as s3://bucket/path/to/file.csv")
        return ref
    if source == ImportSource.sql:
        return ref
    ref = ref.rstrip("/")
    pattern = HF_URL if source == ImportSource.huggingface else KAGGLE_URL
    if m := pattern.search(ref):
        ref = m.group(1)
    if (not HANDLE.match(ref) or any(part in (".", "..") for part in ref.split("/"))
            or (source == ImportSource.kaggle and "/" not in ref)):
        raise ImportError_(f"'{ref}' isn't a valid {source.value} dataset id or link")
    return ref


def session_maker():
    return dbmod.SessionLocal


def start(job_id: uuid.UUID) -> None:
    task = asyncio.create_task(_run(job_id))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


async def mark_interrupted() -> None:
    """On startup, jobs left running by a previous process can't resume: fail them clearly."""
    async with session_maker()() as db:
        await db.execute(update(DatasetImport)
                         .where(DatasetImport.status.in_([JobStatus.queued, JobStatus.running]))
                         .values(status=JobStatus.failed, message="Interrupted by a restart. Try again."))
        await db.commit()


async def _set(job_id: uuid.UUID, **values) -> None:
    async with session_maker()() as db:
        await db.execute(update(DatasetImport).where(DatasetImport.id == job_id).values(**values))
        await db.commit()


async def _run(job_id: uuid.UUID) -> None:
    async with session_maker()() as db:
        job = await db.get(DatasetImport, job_id)
        if job is None:
            return
        source, ref, options, secret, hours = job.source, job.ref, dict(job.options or {}), job.secret, job.refresh_hours
    await _set(job_id, status=JobStatus.running, message="Downloading")
    work = Path(tempfile.mkdtemp(prefix="import-", dir=_cache_dir()))
    try:
        if source == ImportSource.huggingface:
            path, fmt, name = await _fetch_hf(job_id, ref, options, work)
        elif source == ImportSource.kaggle:
            path, fmt, name = await _fetch_kaggle(ref, options, work)
        elif source == ImportSource.url:
            path, fmt, name = await _fetch_url(job_id, ref, work)
        else:
            path, fmt, name = await _fetch_on_worker(job_id, source, ref, options, secret, work)
        await _set(job_id, message="Profiling")
        dataset_id, version = await _save(job_id, path, fmt, name, ref, source)
        values = {"status": JobStatus.completed, "dataset_id": dataset_id, "last_refresh_at": datetime.now(UTC),
                  "message": f"Imported as version {version}" if version > 1 else "Imported"}
        if hours:
            values["next_refresh_at"] = datetime.now(UTC) + timedelta(hours=hours)
        await _set(job_id, **values)
    except Exception as exc:
        log.exception("import %s failed", job_id)
        msg = str(exc) if isinstance(exc, (ImportError_, PermissionError, profiling.UnsupportedFormat)) \
            else f"{type(exc).__name__}: {exc}"
        values = {"status": JobStatus.failed, "message": msg[:1000]}
        if hours:  # try again at the next slot rather than giving up on the schedule
            values["next_refresh_at"] = datetime.now(UTC) + timedelta(hours=hours)
        await _set(job_id, **values)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _cache_dir() -> Path:
    # Under data/ because that folder is shared with the workers, which write SQL and S3 results here.
    d = get_settings().data_dir / "data" / "cache" / "imports"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ Hugging Face

async def _fetch_hf(job_id, ref: str, options: dict, work: Path) -> tuple[Path, DatasetFormat, str]:
    limit = int(get_settings().max_upload_gb * 1024**3)
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0), follow_redirects=True) as c:
        config, split = options.get("config"), options.get("split")
        if not config or not split:
            splits = await hub.hf_splits(ref, c)
            if not splits:
                raise ImportError_("Hugging Face has no viewable files for this dataset")
            pick = next((s for s in splits if s["split"] == (split or "train")), splits[0])
            config, split = config or pick["config"], split or pick["split"]
        urls = await hub.hf_parquet_urls(ref, config, split, c)
        if not urls:
            raise ImportError_(f"No parquet files for config '{config}', split '{split}'")
        shards, done = [], 0
        for i, url in enumerate(urls):
            dest = work / f"shard-{i:05d}.parquet"
            async with c.stream("GET", url, headers=hub._hf_headers()) as r:
                if r.status_code in (401, 403):
                    raise PermissionError("This dataset is gated. Set KERNIQ_HF_TOKEN to access it.")
                r.raise_for_status()
                with dest.open("wb") as f:
                    async for chunk in r.aiter_bytes(1024 * 1024):
                        done += len(chunk)
                        if done > limit:
                            raise ImportError_("Dataset exceeds the size limit (KERNIQ_MAX_UPLOAD_GB)")
                        f.write(chunk)
            shards.append(dest)
            await _set(job_id, bytes_done=done, message=f"Downloading shard {i + 1}/{len(urls)}")
    name = f"{ref.split('/')[-1]}-{config}-{split}" if config != "default" else f"{ref.split('/')[-1]}-{split}"
    out = work / f"{name}.parquet"
    await run_in_threadpool(_merge_parquet, shards, out)
    return out, DatasetFormat.parquet, name


def _merge_parquet(shards: list[Path], out: Path) -> None:
    if len(shards) == 1:
        shards[0].rename(out)
        return
    writer = None
    try:
        for s in shards:
            pf = pq.ParquetFile(s)
            for batch in pf.iter_batches(batch_size=50_000):
                if writer is None:
                    writer = pq.ParquetWriter(out, batch.schema)
                writer.write_batch(batch)
            s.unlink()
    finally:
        if writer:
            writer.close()


# ------------------------------------------------------------------ Kaggle

SUPPORTED = (".csv", ".tsv", ".parquet", ".jsonl", ".json", ".xlsx", ".txt")


def _download_kaggle(ref: str, work: Path) -> Path:
    import kagglehub  # imported lazily: it reads credentials from env at import

    s = get_settings()
    if s.kaggle_username and s.kaggle_key:
        os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"] = s.kaggle_username, s.kaggle_key
    target = work / "kaggle"
    try:
        return Path(kagglehub.dataset_download(ref, output_dir=str(target)))
    except Exception as exc:
        text = str(exc)
        if "403" in text or "401" in text:
            raise PermissionError(
                "Kaggle requires accepting this dataset's terms or a Kaggle API key to download it.") from exc
        if "404" in text:
            raise ImportError_(f"Kaggle dataset '{ref}' was not found") from exc
        raise


def _pick_kaggle_file(root: Path, wanted: str | None) -> tuple[Path, DatasetFormat, str]:
    files = [p for p in root.rglob("*") if p.is_file()]
    if wanted:
        match = [p for p in files if p.relative_to(root).as_posix() == wanted or p.name == wanted]
        if not match:
            raise ImportError_(f"File '{wanted}' isn't in this Kaggle dataset")
        p = match[0]
        return p, profiling.detect_format(p.name), p.stem
    tabular = sorted((p for p in files if p.suffix.lower() in SUPPORTED),
                     key=lambda p: p.stat().st_size, reverse=True)
    if tabular:
        p = tabular[0]
        return p, profiling.detect_format(p.name), p.stem
    images = [p for p in files if p.suffix.lower() in profiling.IMAGE_EXT]
    if images:  # folder-per-class image dataset: zip it in place
        out = root.parent / f"{root.name}.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zf:
            for p in images:
                zf.write(p, p.relative_to(root).as_posix())
        return out, DatasetFormat.images, root.name
    raise ImportError_("No supported files (CSV, Parquet, JSON, Excel, text or images) in this dataset")


async def _fetch_kaggle(ref: str, options: dict, work: Path) -> tuple[Path, DatasetFormat, str]:
    root = await run_in_threadpool(_download_kaggle, ref, work)
    path, fmt, stem = await run_in_threadpool(_pick_kaggle_file, root, options.get("file"))
    return path, fmt, f"{ref.split('/')[-1]}" if fmt == DatasetFormat.images else stem


# ------------------------------------------------------------------ save

async def _save(job_id, path: Path, fmt: DatasetFormat, name: str, ref: str,
                source: ImportSource) -> tuple[uuid.UUID, int]:
    rows, prof = await run_in_threadpool(profiling.profile, path, fmt)
    prof["source"] = {"type": source.value, "ref": ref}
    async with session_maker()() as db:
        job = await db.get(DatasetImport, job_id)
        ds = await db.get(Dataset, job.dataset_id) if job.dataset_id else None
        if ds is not None and ds.format != fmt:
            raise ImportError_(f"The source now gives {fmt.value} instead of {ds.format.value}; import it as a new dataset")
        if ds is None:
            ds = Dataset(project_id=job.project_id, name=name[:200], format=fmt, created_by=job.created_by,
                         description=f"Imported from {source.value}: {ref}")
            db.add(ds)
            await db.flush()
            version = 1
        else:
            version = 1 + (await db.scalar(select(func.max(DatasetVersion.version)).where(DatasetVersion.dataset_id == ds.id)) or 0)
        dest = storage.version_path(job.project_id, ds.id, version, path.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        await run_in_threadpool(shutil.move, str(path), dest)
        size = dest.stat().st_size
        sha = await run_in_threadpool(_sha256, dest)
        db.add(DatasetVersion(dataset_id=ds.id, version=version, original_filename=dest.name,
                              storage_path=str(dest), size_bytes=size, sha256=sha, row_count=rows,
                              profile=prof, created_by=job.created_by))
        await db.commit()
        return ds.id, version


def _sha256(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ any URL

def _check_host(host: str) -> None:
    """Private network addresses are allowed (Kerniq is self-hosted), but not this machine itself or
    cloud metadata endpoints, which could hand out the server's own credentials."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        raise ImportError_(f"Can't find the server {host!r}") from None
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast:
            raise ImportError_("That address points at this server or a metadata service, which isn't allowed")


def _name_from(url: str, content_type: str, disposition: str) -> str:
    m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', disposition or "")
    name = unquote(m.group(1)) if m else unquote(Path(urlparse(url).path).name)
    if "." not in name:
        ext = {"text/csv": ".csv", "application/json": ".json", "application/x-ndjson": ".jsonl", "text/tab-separated-values": ".tsv",
               "application/vnd.apache.parquet": ".parquet", "application/zip": ".zip", "text/plain": ".txt",
               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx"}.get(content_type.split(";")[0].strip())
        name = (name or "download") + (ext or ".csv")
    return re.sub(r"[^\w.-]", "_", name)[:120]


async def _fetch_url(job_id, url: str, work: Path) -> tuple[Path, DatasetFormat, str]:
    limit = int(get_settings().max_upload_gb * 1024**3)
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0), follow_redirects=False) as c:
        for _ in range(6):  # follow redirects by hand so every hop is checked
            u = urlparse(url)
            if u.scheme not in ("http", "https") or not u.hostname:
                raise ImportError_("Redirected to something that isn't an http(s) link")
            await run_in_threadpool(_check_host, u.hostname)
            async with c.stream("GET", url) as r:
                if r.is_redirect:
                    url = str(r.url.join(r.headers.get("location", "")))
                    continue
                if r.status_code in (401, 403):
                    raise PermissionError("The server refused the download (it may need a login)")
                if r.status_code == 404:
                    raise ImportError_("Nothing found at that link (404)")
                r.raise_for_status()
                total = int(r.headers.get("content-length") or 0) or None
                if total and total > limit:
                    raise ImportError_("The file exceeds the size limit (KERNIQ_MAX_UPLOAD_GB)")
                await _set(job_id, bytes_total=total)
                name = _name_from(url, r.headers.get("content-type", ""), r.headers.get("content-disposition", ""))
                dest, done = work / name, 0
                with dest.open("wb") as f:
                    async for chunk in r.aiter_bytes(1024 * 1024):
                        done += len(chunk)
                        if done > limit:
                            raise ImportError_("The file exceeds the size limit (KERNIQ_MAX_UPLOAD_GB)")
                        f.write(chunk)
                        await _set(job_id, bytes_done=done)
                fmt = profiling.detect_format(dest.name)
                return dest, fmt, Path(name).stem
        raise ImportError_("Too many redirects")


# ------------------------------------------------------------------ SQL and S3 (on the worker)

def redact(url: str) -> str:
    """postgresql://user:pass@host/db -> postgresql://user@host/db, for showing and storing as the ref."""
    u = urlparse(url)
    if u.password is None:
        return url
    netloc = (u.username or "") + "@" + (u.hostname or "") + (f":{u.port}" if u.port else "")
    return u._replace(netloc=netloc).geturl()


async def _fetch_on_worker(job_id, source: ImportSource, ref: str, options: dict, secret: str | None,
                           work: Path) -> tuple[Path, DatasetFormat, str]:
    import json

    params = dict(options)
    if secret:
        params.update(json.loads(secretbox.open_(secret)))
    if source == ImportSource.sql:
        dest, fmt = work / "query.parquet", DatasetFormat.parquet
        name = options.get("name") or "query"
        await _set(job_id, message="Running the query on a worker")
    else:
        u = urlparse(ref)
        params["bucket"], params["key"] = u.netloc, u.path.lstrip("/")
        params["max_bytes"] = int(get_settings().max_upload_gb * 1024**3)
        fname = re.sub(r"[^\w.-]", "_", Path(params["key"]).name)[:120] or "object"
        dest = work / fname
        fmt = profiling.detect_format(fname)
        name = Path(fname).stem
        await _set(job_id, message="Downloading on a worker")
    try:
        res = await run_in_threadpool(jobs.run_sync, "kerniq.fetch", [source.value, params, str(dest)], "classic", 6 * 3600)
    except TimeoutError:
        raise ImportError_("No classic worker finished the import in time. Is it running?") from None
    if source == ImportSource.sql and res.get("truncated"):
        await _set(job_id, message=f"Stopped at {res['rows']:,} rows (the row limit)")
    return Path(res["path"]), fmt, name


# ------------------------------------------------------------------ schedule

async def refresh_due() -> int:
    """Start every scheduled import whose time has come. Called once a minute by the API."""
    now = datetime.now(UTC)
    async with session_maker()() as db:
        due = list(await db.scalars(select(DatasetImport.id).where(
            DatasetImport.refresh_hours.is_not(None), DatasetImport.next_refresh_at <= now,
            DatasetImport.status.not_in([JobStatus.queued, JobStatus.running]))))
        if due:
            await db.execute(update(DatasetImport).where(DatasetImport.id.in_(due))
                             .values(status=JobStatus.queued, message="Scheduled refresh", bytes_done=0, next_refresh_at=None))
            await db.commit()
    for job_id in due:
        start(job_id)
    return len(due)


async def scheduler(interval: float = 60.0) -> None:
    while True:
        try:
            await refresh_due()
        except Exception:
            log.warning("scheduled import check failed", exc_info=True)
        await asyncio.sleep(interval)
