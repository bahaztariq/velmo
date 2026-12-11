"""Browse Hugging Face and Kaggle, and import datasets into a project."""

import uuid
from datetime import datetime
from typing import Annotated, Literal

import httpx
from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import select

from kerniq_api import hub, imports
from kerniq_api.deps import DB, CurrentUser, require_project
from kerniq_api.models import DatasetImport, ImportSource
from kerniq_api.schemas import ORM

router = APIRouter(tags=["hub"])

Source = Literal["all", "huggingface", "kaggle"]


@router.get("/hub/datasets")
async def search_datasets(_: CurrentUser, q: str = "", source: Source = "all",
                          limit: Annotated[int, Query(ge=1, le=50)] = 20) -> dict:
    """Searchable list of public datasets, no keys needed."""
    return await hub.search("datasets", q, source, limit)


@router.get("/hub/models")
async def search_models(_: CurrentUser, q: str = "", source: Source = "all",
                        limit: Annotated[int, Query(ge=1, le=50)] = 20) -> dict:
    """Searchable list of public models (importing models arrives with fine-tuning)."""
    return await hub.search("models", q, source, limit)


@router.get("/hub/huggingface/splits")
async def hf_splits(_: CurrentUser, dataset: str) -> list[dict]:
    """Configs and splits of a Hugging Face dataset, to choose what to import."""
    async with httpx.AsyncClient(timeout=hub.TIMEOUT, follow_redirects=True) as c:  # renamed repos redirect
        try:
            return await hub.hf_splits(imports.normalize_ref(ImportSource.huggingface, dataset), c)
        except PermissionError as exc:
            raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from None
        except imports.ImportError_ as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 501:  # the dataset viewer doesn't support this repo (e.g. a loading script)
                raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Hugging Face can't list this dataset's splits. "
                                    "The default (train) split will be imported.") from None
            raise HTTPException(status.HTTP_502_BAD_GATEWAY,
                                f"Hugging Face returned {exc.response.status_code}") from None
        except httpx.HTTPError:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Hugging Face didn't respond. Check the server's internet access.") from None


class ImportIn(BaseModel):
    source: ImportSource
    ref: str = Field(default="", max_length=2000, description="Repo id, Kaggle handle, file link, or s3://bucket/key")
    config: str | None = None
    split: str | None = None
    file: str | None = Field(default=None, description="Kaggle: which file to import")
    # SQL
    connection: str | None = Field(default=None, max_length=2000, description="e.g. postgresql://user:password@host:5432/db")
    query: str | None = Field(default=None, max_length=100_000)
    name: str | None = Field(default=None, max_length=200)
    max_rows: int | None = Field(default=None, ge=1, le=100_000_000)
    # S3 and S3-compatible storage (MinIO, R2, ...)
    access_key: str | None = Field(default=None, max_length=500)
    secret_key: str | None = Field(default=None, max_length=500)
    endpoint: str | None = Field(default=None, max_length=500)
    region: str | None = Field(default=None, max_length=100)
    refresh_hours: int | None = Field(default=None, ge=1, le=24 * 365, description="Re-import every N hours")


class ImportOut(ORM):
    id: uuid.UUID
    project_id: uuid.UUID
    source: ImportSource
    ref: str
    options: dict
    status: str
    bytes_done: int
    bytes_total: int | None
    message: str
    dataset_id: uuid.UUID | None
    refresh_hours: int | None = None
    next_refresh_at: datetime | None = None
    last_refresh_at: datetime | None = None
    has_secret: bool = False


class ScheduleIn(BaseModel):
    refresh_hours: int | None = Field(default=None, ge=1, le=24 * 365)


def _out(job: DatasetImport) -> ImportOut:
    out = ImportOut.model_validate(job)
    out.has_secret = bool(job.secret)
    return out


def _prepare(body: ImportIn) -> tuple[str, dict, str | None]:
    """ref, options and the sealed secret for a new import."""
    import json

    from kerniq_api import fetchers, secretbox

    if body.source == ImportSource.sql:
        conn = (body.connection or "").strip()
        scheme = conn.split("://", 1)[0].split("+")[0].lower() if "://" in conn else ""
        if scheme not in ("postgresql", "postgres", "mysql", "mariadb", "mssql"):
            raise ValueError("Give a connection like postgresql://user:password@host:5432/database (PostgreSQL, MySQL, MariaDB or SQL Server)")
        fetchers.check_query(body.query or "")
        opts = {"query": body.query.strip(), "name": (body.name or "query").strip()[:200]}
        if body.max_rows:
            opts["max_rows"] = body.max_rows
        return imports.redact(conn), opts, secretbox.seal(json.dumps({"url": conn}))
    if body.source == ImportSource.s3:
        ref = imports.normalize_ref(body.source, body.ref)
        opts = {k: v for k, v in {"endpoint": body.endpoint, "region": body.region}.items() if v}
        if opts.get("endpoint") and not opts["endpoint"].startswith(("http://", "https://")):
            raise ValueError("The endpoint must be an http(s) address, e.g. https://minio.example.com")
        secret = secretbox.seal(json.dumps({"access_key": body.access_key, "secret_key": body.secret_key or ""})) if body.access_key else None
        return ref, opts, secret
    ref = imports.normalize_ref(body.source, body.ref)
    return ref, {k: v for k, v in body.model_dump(include={"config", "split", "file"}).items() if v}, None


@router.post("/projects/{project_id}/imports", response_model=ImportOut, status_code=202)
async def start_import(project_id: uuid.UUID, body: ImportIn, db: DB, user: CurrentUser) -> ImportOut:
    await require_project(db, project_id, user)
    try:
        ref, opts, secret = _prepare(body)
    except (imports.ImportError_, ValueError) as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
    job = DatasetImport(project_id=project_id, source=body.source, ref=ref, options=opts, secret=secret,
                        refresh_hours=body.refresh_hours, created_by=user.id)
    db.add(job)
    await db.commit()
    imports.start(job.id)
    return _out(job)


async def _job(db, import_id: uuid.UUID, user) -> DatasetImport:
    job = await db.get(DatasetImport, import_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Import not found")
    try:
        await require_project(db, job.project_id, user)
    except HTTPException:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Import not found") from None
    return job


@router.patch("/imports/{import_id}", response_model=ImportOut)
async def set_schedule(import_id: uuid.UUID, body: ScheduleIn, db: DB, user: CurrentUser) -> ImportOut:
    """Turn a scheduled refresh on, change it, or stop it (refresh_hours null)."""
    from datetime import UTC, timedelta

    job = await _job(db, import_id, user)
    job.refresh_hours = body.refresh_hours
    job.next_refresh_at = (datetime.now(UTC) + timedelta(hours=body.refresh_hours)) if body.refresh_hours else None
    await db.commit()
    return _out(job)


@router.post("/imports/{import_id}/run", response_model=ImportOut, status_code=202)
async def run_now(import_id: uuid.UUID, db: DB, user: CurrentUser) -> ImportOut:
    """Import again now; when the first run made a dataset, this adds a new version to it."""
    from kerniq_api.models import JobStatus

    job = await _job(db, import_id, user)
    if job.status in (JobStatus.queued, JobStatus.running):
        raise HTTPException(status.HTTP_409_CONFLICT, "This import is already running")
    job.status, job.message, job.bytes_done = JobStatus.queued, "Queued", 0
    await db.commit()
    imports.start(job.id)
    return _out(job)


@router.get("/projects/{project_id}/imports", response_model=list[ImportOut])
async def list_imports(project_id: uuid.UUID, db: DB, user: CurrentUser) -> list[ImportOut]:
    await require_project(db, project_id, user)
    return [_out(j) for j in await db.scalars(select(DatasetImport).where(DatasetImport.project_id == project_id)
                                              .order_by(DatasetImport.created_at.desc()).limit(50))]


@router.get("/imports/{import_id}", response_model=ImportOut)
async def get_import(import_id: uuid.UUID, db: DB, user: CurrentUser) -> ImportOut:
    return _out(await _job(db, import_id, user))
