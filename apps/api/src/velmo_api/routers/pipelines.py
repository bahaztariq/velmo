"""Saved preprocessing pipelines, live previews, and the cleaned dataset they produce (computed by the classic worker)."""

import uuid

from fastapi import APIRouter, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from sqlalchemy import select
from starlette.background import BackgroundTask

from velmo_api import jobs, profiling, steptables, storage
from velmo_api.catalog import PREPROCESSING_STEPS
from velmo_api.config import get_settings
from velmo_api.deps import DB, CurrentUser, require_project
from velmo_api.imports import _sha256
from velmo_api.models import (
    Dataset,
    DatasetFormat,
    DatasetVersion,
    PreprocessingPipeline,
    User,
)
from velmo_api.profiling import TABULAR
from velmo_api.routers.datasets import _version
from velmo_api.schemas import (
    DatasetOut,
    PipelineDatasetIn,
    PipelineExportIn,
    PipelineIn,
    PipelineOut,
    PipelinePreviewIn,
)

router = APIRouter(tags=["pipelines"])
CLEAN_TIMEOUT = 3600.0  # a whole dataset, not a sample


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


async def _source(db, project_id: uuid.UUID, body: PipelinePreviewIn, user: User) -> tuple[Dataset, DatasetVersion, list]:
    """Check the request and return the dataset, its version and the worker's arguments (file, format, steps, target)."""
    await require_project(db, project_id, user)
    _check_steps(body.steps)
    ds = await db.get(Dataset, body.dataset_id)
    if ds is None or ds.project_id != project_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found in this project")
    if ds.format not in TABULAR:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Preprocessing works on tabular datasets")
    v = _version(ds, body.version)
    return ds, v, [v.storage_path, ds.format.value, await steptables.resolve(db, project_id, body.steps), body.target]


async def _on_worker(name: str, args: list, timeout: float) -> dict:
    try:
        return await run_in_threadpool(jobs.run_sync, name, args, jobs.QUICK, timeout)
    except TimeoutError:
        raise HTTPException(status.HTTP_504_GATEWAY_TIMEOUT,
                            f"No answer after {timeout / 60:.0f} minutes. The preview worker is busy with other data, or isn't running.") from None
    except Exception as exc:  # noqa: BLE001 - surface the worker's error to the builder
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"{type(exc).__name__}: {exc}"[:600]) from None


@router.post("/projects/{project_id}/pipelines/preview")
async def preview(project_id: uuid.UUID, body: PipelinePreviewIn, db: DB, user: CurrentUser) -> dict:
    _, _, args = await _source(db, project_id, body, user)
    return await _on_worker("velmo.classic.preview", args, 120)


@router.post("/projects/{project_id}/pipelines/export")
async def export_cleaned(project_id: uuid.UUID, body: PipelineExportIn, db: DB, user: CurrentUser) -> FileResponse:
    """Run these steps over the whole dataset and download the result."""
    ds, _, args = await _source(db, project_id, body, user)
    # Under data/ because that folder is shared with the workers.
    out = get_settings().data_dir / "data" / "cache" / "cleaned" / f"{uuid.uuid4().hex}.{body.format}"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        await _on_worker("velmo.classic.clean_file", [*args, str(out), body.format], CLEAN_TIMEOUT)
    except BaseException:
        out.unlink(missing_ok=True)
        raise
    return FileResponse(out, filename=f"{storage.safe_name(ds.name)}_cleaned.{body.format}", media_type="application/octet-stream",
                        background=BackgroundTask(out.unlink, missing_ok=True))


@router.post("/projects/{project_id}/pipelines/save-dataset", response_model=DatasetOut, status_code=201)
async def save_cleaned(project_id: uuid.UUID, body: PipelineDatasetIn, db: DB, user: CurrentUser) -> Dataset:
    """Run these steps over the whole dataset and keep the result as a new dataset in the project."""
    src, v, args = await _source(db, project_id, body, user)
    origin = f"{src.name} v{v.version}"
    ds = Dataset(project_id=project_id, name=body.name.strip() or f"{src.name} cleaned"[:200],
                 description=f"Made from {origin} with {len(body.steps)} preprocessing step{'' if len(body.steps) == 1 else 's'}",
                 format=DatasetFormat.parquet, created_by=user.id)
    db.add(ds)
    await db.flush()
    dataset_id = ds.id  # read before a rollback expires it
    dest = storage.version_path(project_id, dataset_id, 1, "cleaned.parquet")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        await _on_worker("velmo.classic.clean_file", [*args, str(dest), "parquet"], CLEAN_TIMEOUT)
        rows, prof = await run_in_threadpool(profiling.profile, dest, DatasetFormat.parquet)
        prof["source"] = {"type": "pipeline", "ref": origin}
        db.add(DatasetVersion(dataset_id=dataset_id, version=1, original_filename="cleaned.parquet", storage_path=str(dest),
                              size_bytes=dest.stat().st_size, sha256=await run_in_threadpool(_sha256, dest), row_count=rows,
                              profile=prof, created_by=user.id))
        await db.commit()
    except BaseException:
        await db.rollback()
        storage.remove_dataset(project_id, dataset_id)
        raise
    await db.refresh(ds, ["versions"])
    return ds


@router.post("/projects/{project_id}/pipelines/code")
async def pipeline_code(project_id: uuid.UUID, body: PipelinePreviewIn, db: DB, user: CurrentUser) -> dict:
    """A standalone script that applies these steps (split first, fitted on training rows) and writes the prepared splits."""
    from velmo_api.codegen import classic_script

    await require_project(db, project_id, user)
    _check_steps(body.steps)
    ds = await db.get(Dataset, body.dataset_id)
    if ds is None or ds.project_id != project_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found in this project")
    v = _version(ds, body.version)
    cfg = {"task": body.task or ("classification" if body.target else "clustering"), "target": body.target, "preprocessing": body.steps, "seed": 42}
    return {"filename": "prepare_data.py", "code": classic_script(cfg, v.original_filename or "data.csv", model=False), "config": {"steps": body.steps}}
