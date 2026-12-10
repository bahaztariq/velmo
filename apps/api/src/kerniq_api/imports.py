"""Background imports of Hugging Face and Kaggle datasets into a project.

Phase 1 runs imports as asyncio tasks inside the API process (they're network-
and disk-bound). They move to the job queue with the training workers in Phase 2.
"""

import asyncio
import logging
import os
import re
import shutil
import tempfile
import uuid
import zipfile
from pathlib import Path

import httpx
import pyarrow.parquet as pq
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import update

from kerniq_api import db as dbmod
from kerniq_api import hub, profiling, storage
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
    ref = ref.strip().rstrip("/")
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
        source, ref, options = job.source, job.ref, dict(job.options or {})
    await _set(job_id, status=JobStatus.running, message="Downloading")
    work = Path(tempfile.mkdtemp(prefix="import-", dir=_cache_dir()))
    try:
        if source == ImportSource.huggingface:
            path, fmt, name = await _fetch_hf(job_id, ref, options, work)
        else:
            path, fmt, name = await _fetch_kaggle(ref, options, work)
        await _set(job_id, message="Profiling")
        dataset_id = await _save(job_id, path, fmt, name, ref, source)
        await _set(job_id, status=JobStatus.completed, message="Imported", dataset_id=dataset_id)
    except Exception as exc:
        log.exception("import %s failed", job_id)
        msg = str(exc) if isinstance(exc, (ImportError_, PermissionError, profiling.UnsupportedFormat)) \
            else f"{type(exc).__name__}: {exc}"
        await _set(job_id, status=JobStatus.failed, message=msg[:1000])
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _cache_dir() -> Path:
    d = get_settings().data_dir / "cache" / "imports"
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
                source: ImportSource) -> uuid.UUID:
    rows, prof = await run_in_threadpool(profiling.profile, path, fmt)
    prof["source"] = {"type": source.value, "ref": ref}
    async with session_maker()() as db:
        job = await db.get(DatasetImport, job_id)
        ds = Dataset(project_id=job.project_id, name=name[:200], format=fmt, created_by=job.created_by,
                     description=f"Imported from {source.value}: {ref}")
        db.add(ds)
        await db.flush()
        dest = storage.version_path(job.project_id, ds.id, 1, path.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        await run_in_threadpool(shutil.move, str(path), dest)
        size = dest.stat().st_size
        sha = await run_in_threadpool(_sha256, dest)
        db.add(DatasetVersion(dataset_id=ds.id, version=1, original_filename=dest.name,
                              storage_path=str(dest), size_bytes=size, sha256=sha, row_count=rows,
                              profile=prof, created_by=job.created_by))
        await db.commit()
        return ds.id


def _sha256(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()
