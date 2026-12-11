"""Saved preprocessing pipelines and live previews (computed by the classic worker)."""

import uuid

from fastapi import APIRouter, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select

from kerniq_api import jobs, steptables
from kerniq_api.catalog import PREPROCESSING_STEPS
from kerniq_api.deps import DB, CurrentUser, require_project
from kerniq_api.models import Dataset, PreprocessingPipeline, User
from kerniq_api.profiling import TABULAR
from kerniq_api.routers.datasets import _version
from kerniq_api.schemas import PipelineIn, PipelineOut, PipelinePreviewIn

router = APIRouter(tags=["pipelines"])


def _check_steps(steps: list[dict]) -> None:
    steps[:] = steptables.clean(steps)
    for s in steps:
        if not isinstance(s, dict) or s.get("type") not in PREPROCESSING_STEPS:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Unknown step {s!r}"[:200])


async def _pipeline(db, pipeline_id: uuid.UUID, user: User) -> PreprocessingPipeline:
    p = await db.get(PreprocessingPipeline, pipeline_id)
    if p is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Pipeline not found")
    try:
        await require_project(db, p.project_id, user)
    except HTTPException:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Pipeline not found") from None
    return p


@router.get("/projects/{project_id}/pipelines", response_model=list[PipelineOut])
async def list_pipelines(project_id: uuid.UUID, db: DB, user: CurrentUser) -> list[PreprocessingPipeline]:
    await require_project(db, project_id, user)
    return list(await db.scalars(select(PreprocessingPipeline).where(PreprocessingPipeline.project_id == project_id)
                                 .order_by(PreprocessingPipeline.updated_at.desc())))


@router.post("/projects/{project_id}/pipelines", response_model=PipelineOut, status_code=201)
async def create_pipeline(project_id: uuid.UUID, body: PipelineIn, db: DB, user: CurrentUser) -> PreprocessingPipeline:
    await require_project(db, project_id, user)
    _check_steps(body.steps)
    p = PreprocessingPipeline(project_id=project_id, created_by=user.id, **body.model_dump())
    db.add(p)
    await db.commit()
    await db.refresh(p)
    return p


@router.get("/pipelines/{pipeline_id}", response_model=PipelineOut)
async def read_pipeline(pipeline_id: uuid.UUID, db: DB, user: CurrentUser) -> PreprocessingPipeline:
    return await _pipeline(db, pipeline_id, user)


@router.put("/pipelines/{pipeline_id}", response_model=PipelineOut)
async def update_pipeline(pipeline_id: uuid.UUID, body: PipelineIn, db: DB, user: CurrentUser) -> PreprocessingPipeline:
    p = await _pipeline(db, pipeline_id, user)
    _check_steps(body.steps)
    for k, v in body.model_dump().items():
        setattr(p, k, v)
    await db.commit()
    await db.refresh(p)
    return p


@router.delete("/pipelines/{pipeline_id}", status_code=204)
async def delete_pipeline(pipeline_id: uuid.UUID, db: DB, user: CurrentUser) -> None:
    p = await _pipeline(db, pipeline_id, user)
    await db.delete(p)
    await db.commit()


@router.post("/projects/{project_id}/pipelines/preview")
async def preview(project_id: uuid.UUID, body: PipelinePreviewIn, db: DB, user: CurrentUser) -> dict:
    await require_project(db, project_id, user)
    _check_steps(body.steps)
    ds = await db.get(Dataset, body.dataset_id)
    if ds is None or ds.project_id != project_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found in this project")
    if ds.format not in TABULAR:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Preprocessing works on tabular datasets")
    v = _version(ds, body.version)
    steps = await steptables.resolve(db, project_id, body.steps)
    try:
        return await run_in_threadpool(jobs.run_sync, "kerniq.classic.preview",
                                       [v.storage_path, ds.format.value, steps, body.task, body.target], "classic", 120)
    except TimeoutError:
        raise HTTPException(status.HTTP_504_GATEWAY_TIMEOUT, "No classic ML worker answered. Is it running?") from None
    except Exception as exc:  # noqa: BLE001 - surface the worker's error to the builder
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"{type(exc).__name__}: {exc}"[:600]) from None


@router.post("/projects/{project_id}/pipelines/code")
async def pipeline_code(project_id: uuid.UUID, body: PipelinePreviewIn, db: DB, user: CurrentUser) -> dict:
    """A standalone script that applies these steps (split first, fitted on training rows) and writes the prepared splits."""
    from kerniq_api.codegen import classic_script

    await require_project(db, project_id, user)
    _check_steps(body.steps)
    ds = await db.get(Dataset, body.dataset_id)
    if ds is None or ds.project_id != project_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found in this project")
    v = _version(ds, body.version)
    cfg = {"task": body.task or ("classification" if body.target else "clustering"), "target": body.target, "preprocessing": body.steps, "seed": 42}
    return {"filename": "prepare_data.py", "code": classic_script(cfg, v.original_filename or "data.csv", model=False), "config": {"steps": body.steps}}
