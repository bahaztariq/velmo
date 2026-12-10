"""Experiments: create and launch training jobs, follow them, compare, reproduce, export."""

import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from sqlalchemy import delete, select

from kerniq_api import jobs
from kerniq_api.catalog import ALGORITHMS, PREPROCESSING_STEPS, SUPERVISED, TASKS
from kerniq_api.deps import DB, CurrentUser, require_project
from kerniq_api.models import (
    ACTIVE_STATUSES,
    Artifact,
    Dataset,
    DatasetVersion,
    Experiment,
    ExperimentMetric,
    Framework,
    Project,
    RunStatus,
    User,
)
from kerniq_api.schemas import (
    ArtifactOut,
    ExperimentDetail,
    ExperimentIn,
    ExperimentOut,
    ExperimentPatch,
    ExportIn,
    PredictIn,
)

router = APIRouter(tags=["experiments"])

# Frameworks whose engines are built. Others are rejected rather than queued forever.
AVAILABLE_FRAMEWORKS = {Framework.sklearn}


@router.get("/catalog/classic")
async def classic_catalog() -> dict:
    return {"tasks": TASKS, "supervised": sorted(SUPERVISED), "algorithms": ALGORITHMS,
            "preprocessing": PREPROCESSING_STEPS}


async def get_experiment(db, experiment_id: uuid.UUID, user: User, min_role=None) -> Experiment:
    exp = await db.get(Experiment, experiment_id)
    if exp is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Experiment not found")
    try:
        if min_role is None:
            await require_project(db, exp.project_id, user)
        else:
            await require_project(db, exp.project_id, user, min_role)
    except HTTPException as exc:
        if exc.status_code == 404:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Experiment not found") from None
        raise
    return exp


def _validate_classic(body: ExperimentIn, columns: list[str]) -> None:
    def bad(msg: str):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, msg)

    spec = ALGORITHMS.get(body.algorithm)
    if spec is None:
        bad(f"Unknown algorithm '{body.algorithm}'")
    if spec["task"] != body.task:
        bad(f"{spec['label']} is a {spec['task']} algorithm, not {body.task}")
    cfg = body.config
    for step in cfg.get("preprocessing") or []:
        if not isinstance(step, dict) or step.get("type") not in PREPROCESSING_STEPS:
            bad(f"Unknown preprocessing step: {step.get('type') if isinstance(step, dict) else step}")
    if body.task in SUPERVISED:
        target = cfg.get("target")
        if not target:
            bad("Choose a target column")
        if columns and target not in columns:
            bad(f"Target column '{target}' isn't in the dataset")
    features = cfg.get("features") or []
    unknown = [f for f in features if columns and f not in columns]
    if unknown:
        bad(f"Unknown feature columns: {', '.join(unknown[:5])}")
    split = cfg.get("split") or {}
    test, val = float(split.get("test_size", 0.2)), float(split.get("val_size", 0.1))
    if not (0 <= test < 0.9 and 0 <= val < 0.9 and test + val < 0.9):
        bad("Test and validation shares must leave at least 10% of rows for training")
    search = cfg.get("search") or {}
    if search.get("method", "none") not in ("none", "grid", "random", "bayesian"):
        bad("Search method must be none, grid, random or bayesian")
    if search.get("method", "none") != "none":
        names = {p["name"] for p in spec["params"]}
        if not search.get("space"):
            bad("Choose at least one hyperparameter to search")
        extra = set(search["space"]) - names
        if extra:
            bad(f"{spec['label']} has no parameter {', '.join(sorted(extra))}")
        if not 1 <= int(search.get("n_trials", 20)) <= 500:
            bad("Trials must be between 1 and 500")
    folds = int((cfg.get("cv") or {}).get("folds") or 0)
    if folds and not 2 <= folds <= 20:
        bad("Cross-validation folds must be between 2 and 20")


async def _launch(db, exp: Experiment) -> None:
    """Queue the job. If the queue can't be reached, the experiment fails visibly."""
    exp.status = RunStatus.queued
    exp.queued_at = datetime.now(UTC)
    exp.message = "Waiting for a worker"
    await db.commit()
    try:
        exp.task_id = await run_in_threadpool(jobs.enqueue_training, str(exp.id), exp.framework)
    except Exception as exc:  # noqa: BLE001
        exp.status = RunStatus.failed
        exp.message = "Failed"
        exp.error = f"Could not reach the job queue: {exc}"[:2000]
        exp.finished_at = datetime.now(UTC)
    await db.commit()
    await db.refresh(exp)


@router.post("/projects/{project_id}/experiments", response_model=ExperimentOut, status_code=201)
async def create_experiment(project_id: uuid.UUID, body: ExperimentIn, db: DB, user: CurrentUser,
                            launch: bool = True) -> Experiment:
    project = await require_project(db, project_id, user)
    if body.framework not in AVAILABLE_FRAMEWORKS:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            f"The {body.framework.value} engine isn't available yet")
    version = None
    columns: list[str] = []
    if body.dataset_id:
        ds = await db.get(Dataset, body.dataset_id)
        if ds is None or ds.project_id != project.id:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found in this project")
        q = select(DatasetVersion).where(DatasetVersion.dataset_id == ds.id)
        q = q.where(DatasetVersion.version == body.dataset_version) if body.dataset_version else \
            q.order_by(DatasetVersion.version.desc()).limit(1)
        version = await db.scalar(q)
        if version is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset version not found")
        columns = [c["name"] for c in (version.profile or {}).get("columns", [])]
    elif body.framework == Framework.sklearn:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Choose a dataset")
    if body.framework == Framework.sklearn:
        _validate_classic(body, columns)
    exp = Experiment(project_id=project.id, name=body.name, framework=body.framework, task=body.task,
                     algorithm=body.algorithm, dataset_id=body.dataset_id,
                     dataset_version=version.version if version else None,
                     config={"task": body.task, "algorithm": body.algorithm, "seed": 42, **body.config},
                     tags=body.tags, created_by=user.id)
    db.add(exp)
    await db.flush()
    if launch:
        await _launch(db, exp)
    else:
        await db.commit()
        await db.refresh(exp)
    return exp


@router.get("/projects/{project_id}/experiments", response_model=list[ExperimentOut])
async def list_experiments(project_id: uuid.UUID, db: DB, user: CurrentUser,
                           status_: Annotated[RunStatus | None, Query(alias="status")] = None) -> list[Experiment]:
    await require_project(db, project_id, user)
    q = select(Experiment).where(Experiment.project_id == project_id)
    if status_:
        q = q.where(Experiment.status == status_)
    return list(await db.scalars(q.order_by(Experiment.created_at.desc()).limit(500)))


@router.get("/workspaces/{workspace_id}/experiments", response_model=list[ExperimentOut])
async def list_workspace_experiments(workspace_id: uuid.UUID, db: DB, user: CurrentUser,
                                     active: bool = False) -> list[Experiment]:
    from kerniq_api.deps import require_workspace

    await require_workspace(db, workspace_id, user)
    q = select(Experiment).join(Project, Project.id == Experiment.project_id).where(Project.workspace_id == workspace_id)
    if active:
        q = q.where(Experiment.status.in_(ACTIVE_STATUSES))
    return list(await db.scalars(q.order_by(Experiment.created_at.desc()).limit(500)))


@router.get("/experiments/compare", response_model=list[ExperimentDetail])
async def compare(db: DB, user: CurrentUser, ids: Annotated[list[uuid.UUID], Query(max_length=10)]) -> list[Experiment]:
    return [await get_experiment(db, i, user) for i in ids]


@router.get("/experiments/{experiment_id}", response_model=ExperimentDetail)
async def read_experiment(experiment_id: uuid.UUID, db: DB, user: CurrentUser) -> Experiment:
    return await get_experiment(db, experiment_id, user)


@router.patch("/experiments/{experiment_id}", response_model=ExperimentDetail)
async def update_experiment(experiment_id: uuid.UUID, body: ExperimentPatch, db: DB, user: CurrentUser) -> Experiment:
    exp = await get_experiment(db, experiment_id, user)
    for k, v in body.model_dump(exclude_none=True).items():
        setattr(exp, k, v)
    await db.commit()
    await db.refresh(exp)
    return exp


@router.get("/experiments/{experiment_id}/metrics")
async def experiment_metrics(experiment_id: uuid.UUID, db: DB, user: CurrentUser) -> dict[str, list[list[float]]]:
    """Every logged series as {name: [[step, value], ...]}."""
    await get_experiment(db, experiment_id, user)
    rows = await db.execute(select(ExperimentMetric.name, ExperimentMetric.step, ExperimentMetric.value)
                            .where(ExperimentMetric.experiment_id == experiment_id)
                            .order_by(ExperimentMetric.name, ExperimentMetric.step, ExperimentMetric.id))
    series: dict[str, list[list[float]]] = defaultdict(list)
    for name, step, value in rows:
        series[name].append([step, value])
    return series


@router.post("/experiments/{experiment_id}/cancel", response_model=ExperimentDetail)
async def cancel_experiment(experiment_id: uuid.UUID, db: DB, user: CurrentUser) -> Experiment:
    exp = await get_experiment(db, experiment_id, user)
    if exp.status not in ACTIVE_STATUSES:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Experiment is already {exp.status.value}")
    exp.status = RunStatus.cancelled
    exp.message = "Cancelled"
    exp.finished_at = datetime.now(UTC)
    await db.commit()
    try:
        await run_in_threadpool(jobs.cancel, exp.task_id)
    except Exception:  # noqa: BLE001,S110 - the worker also checks the status between steps
        pass
    await db.refresh(exp)
    return exp


@router.post("/experiments/{experiment_id}/reproduce", response_model=ExperimentOut, status_code=201)
async def reproduce(experiment_id: uuid.UUID, db: DB, user: CurrentUser) -> Experiment:
    """Run again with the same data version, configuration and seed."""
    src = await get_experiment(db, experiment_id, user)
    exp = Experiment(project_id=src.project_id, name=f"{src.name} (rerun)"[:200], framework=src.framework, task=src.task,
                     algorithm=src.algorithm, dataset_id=src.dataset_id, dataset_version=src.dataset_version,
                     config=dict(src.config), tags=list(src.tags), parent_id=src.id, created_by=user.id)
    db.add(exp)
    await db.flush()
    await _launch(db, exp)
    return exp


@router.delete("/experiments/{experiment_id}", status_code=204)
async def delete_experiment(experiment_id: uuid.UUID, db: DB, user: CurrentUser) -> None:
    exp = await get_experiment(db, experiment_id, user)
    if exp.status in ACTIVE_STATUSES:
        raise HTTPException(status.HTTP_409_CONFLICT, "Cancel the run before deleting it")
    paths = list(await db.scalars(select(Artifact.path).where(Artifact.experiment_id == exp.id)))
    await db.execute(delete(Experiment).where(Experiment.id == exp.id))
    await db.commit()
    for p in paths:
        Path(p).unlink(missing_ok=True)


# ---- artifacts
@router.get("/experiments/{experiment_id}/artifacts", response_model=list[ArtifactOut])
async def list_artifacts(experiment_id: uuid.UUID, db: DB, user: CurrentUser) -> list[Artifact]:
    await get_experiment(db, experiment_id, user)
    return list(await db.scalars(select(Artifact).where(Artifact.experiment_id == experiment_id)
                                 .order_by(Artifact.created_at)))


async def _artifact(db, artifact_id: uuid.UUID, user: User) -> Artifact:
    art = await db.get(Artifact, artifact_id)
    if art is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Artifact not found")
    try:
        await get_experiment(db, art.experiment_id, user)
    except HTTPException:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Artifact not found") from None
    return art


@router.get("/artifacts/{artifact_id}/download")
async def download_artifact(artifact_id: uuid.UUID, db: DB, user: CurrentUser) -> FileResponse:
    art = await _artifact(db, artifact_id, user)
    path = Path(art.path)
    if not path.is_file():
        raise HTTPException(status.HTTP_410_GONE, "The artifact file is missing on disk")
    exp = await db.get(Experiment, art.experiment_id)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in exp.name)[:60] or "model"
    return FileResponse(path, filename=f"{safe}{path.suffix}", media_type="application/octet-stream")


@router.post("/artifacts/{artifact_id}/export", response_model=ArtifactOut)
async def export_artifact(artifact_id: uuid.UUID, body: ExportIn, db: DB, user: CurrentUser) -> Artifact:
    art = await _artifact(db, artifact_id, user)
    if art.format != "joblib":
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Exports start from the joblib model")
    try:
        res = await run_in_threadpool(jobs.run_sync, "kerniq.classic.export", [str(art.id), body.format], "classic", 300)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Export failed: {exc}"[:500]) from None
    return await db.get(Artifact, uuid.UUID(res["artifact_id"]))


@router.post("/experiments/{experiment_id}/predict")
async def predict(experiment_id: uuid.UUID, body: PredictIn, db: DB, user: CurrentUser) -> dict:
    exp = await get_experiment(db, experiment_id, user)
    if exp.status != RunStatus.completed:
        raise HTTPException(status.HTTP_409_CONFLICT, "Only completed runs can make predictions")
    art = await db.scalar(select(Artifact).where(Artifact.experiment_id == exp.id, Artifact.format == "joblib"))
    if art is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This run has no saved model")
    try:
        return await run_in_threadpool(jobs.run_sync, "kerniq.classic.predict", [art.path, body.rows], "classic", 60)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Prediction failed: {exc}"[:500]) from None
