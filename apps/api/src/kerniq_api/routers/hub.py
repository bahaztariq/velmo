"""Browse Hugging Face and Kaggle, and import datasets into a project."""

import uuid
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
    async with httpx.AsyncClient(timeout=hub.TIMEOUT) as c:
        try:
            return await hub.hf_splits(imports.normalize_ref(ImportSource.huggingface, dataset), c)
        except PermissionError as exc:
            raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from None
        except imports.ImportError_ as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
        except httpx.HTTPStatusError as exc:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY,
                                f"Hugging Face returned {exc.response.status_code}") from None


class ImportIn(BaseModel):
    source: ImportSource
    ref: str = Field(min_length=1, max_length=500, description="Repo id, Kaggle handle, or link")
    config: str | None = None
    split: str | None = None
    file: str | None = Field(default=None, description="Kaggle: which file to import")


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


@router.post("/projects/{project_id}/imports", response_model=ImportOut, status_code=202)
async def start_import(project_id: uuid.UUID, body: ImportIn, db: DB, user: CurrentUser) -> DatasetImport:
    await require_project(db, project_id, user)
    try:
        ref = imports.normalize_ref(body.source, body.ref)
    except imports.ImportError_ as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
    opts = {k: v for k, v in body.model_dump(include={"config", "split", "file"}).items() if v}
    job = DatasetImport(project_id=project_id, source=body.source, ref=ref, options=opts,
                        created_by=user.id)
    db.add(job)
    await db.commit()
    imports.start(job.id)
    return job


@router.get("/projects/{project_id}/imports", response_model=list[ImportOut])
async def list_imports(project_id: uuid.UUID, db: DB, user: CurrentUser) -> list[DatasetImport]:
    await require_project(db, project_id, user)
    return list(await db.scalars(select(DatasetImport).where(DatasetImport.project_id == project_id)
                                 .order_by(DatasetImport.created_at.desc()).limit(50)))


@router.get("/imports/{import_id}", response_model=ImportOut)
async def get_import(import_id: uuid.UUID, db: DB, user: CurrentUser) -> DatasetImport:
    job = await db.get(DatasetImport, import_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Import not found")
    await require_project(db, job.project_id, user)
    return job
