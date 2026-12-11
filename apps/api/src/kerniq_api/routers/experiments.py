"""Experiments: create and launch training jobs, follow them, compare, reproduce, export."""

import base64
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import delete, select

from kerniq_api import jobs, netspec, steptables
from kerniq_api.catalog import (
    ALGORITHMS,
    CV_STRATEGIES,
    FORECAST_FREQS,
    PREPROCESSING_STEPS,
    SCORING,
    SPLIT_METHODS,
    SUPERVISED,
    TASKS,
)
from kerniq_api.deps import DB, CurrentUser, require_project
from kerniq_api.models import (
    ACTIVE_STATUSES,
    Artifact,
    Dataset,
    DatasetFormat,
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
AVAILABLE_FRAMEWORKS = {Framework.sklearn, Framework.pytorch, Framework.keras, Framework.finetune}
DEEP = {Framework.pytorch, Framework.keras}

# Which worker queue and task prefix serves each saved model format, and what it can export to.
MODEL_FORMATS = {
    "joblib": ("classic", "kerniq.classic", {"pickle", "onnx"}),
    "pt": ("torch", "kerniq.torch", {"torchscript", "onnx", "safetensors"}),
    "keras": ("tensorflow", "kerniq.keras", {"savedmodel"}),
}
# Fine-tuned language models export on the fine-tuning worker (they don't take tabular predictions).
FINETUNE_FORMATS = {"hf-adapter": {"merged", "gguf"}, "hf": {"gguf"}}
OPTIMIZERS = ["adamw", "adam", "sgd", "rmsprop", "nadam", "radam", "adamax", "adagrad", "adadelta"]
TORCH_ONLY_OPTIMIZERS = {"radam"}
SCHEDULERS = ["none", "step", "cosine", "plateau", "exponential", "cosine_restarts"]
LOSSES = {"classification": ["cross_entropy", "focal"], "regression": ["mse", "mae", "huber"]}
INITS = ["default", "xavier_uniform", "xavier_normal", "kaiming_uniform", "kaiming_normal", "orthogonal"]
AUGMENTATIONS = {"flip": "Horizontal flip", "vflip": "Vertical flip", "rotate": "Rotate up to N degrees",
                 "brightness": "Brightness change up to this share", "contrast": "Contrast change up to this share",
                 "zoom": "Random crop up to this share, resized back"}


@router.get("/catalog/classic")
async def classic_catalog() -> dict:
    from kerniq_api.catalog import AUTOML_CANDIDATES

    return {"tasks": TASKS, "supervised": sorted(SUPERVISED), "algorithms": ALGORITHMS, "automl_candidates": AUTOML_CANDIDATES,
            "preprocessing": PREPROCESSING_STEPS, "scoring": SCORING, "split_methods": SPLIT_METHODS, "cv_strategies": CV_STRATEGIES}


@router.get("/catalog/deep")
async def deep_catalog() -> dict:
    return {"layers": netspec.LAYERS, "templates": netspec.TEMPLATES, "optimizers": OPTIMIZERS, "schedulers": SCHEDULERS,
            "torch_only_optimizers": sorted(TORCH_ONLY_OPTIMIZERS), "losses": LOSSES, "inits": INITS,
            "augmentations": AUGMENTATIONS, "tasks": ["classification", "regression"]}


@router.post("/netspec/check")
async def check_network(body: dict) -> dict:
    """Shapes and parameter counts per layer, or the first layer that doesn't fit."""
    try:
        return {"ok": True, **netspec.infer(body.get("layers") or [], body.get("input_shape") or [], int(body.get("n_outputs") or 2))}
    except netspec.SpecError as exc:
        return {"ok": False, "error": str(exc), "index": exc.index}
    except (TypeError, ValueError) as exc:
        return {"ok": False, "error": str(exc), "index": -1}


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


COLUMN_MAKING_STEPS = {"join", "group_aggregate", "pivot", "unpivot", "lag_features", "create_feature", "datetime_features", "custom_python"}


def _validate_classic(body: ExperimentIn, columns: list[str]) -> None:
    def bad(msg: str):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, msg)

    if body.algorithm == "automl":
        if body.task not in ("classification", "regression"):
            bad("AutoML covers classification and regression")
        auto = body.config.get("automl") or {}
        for a in auto.get("algorithms") or []:
            if a not in ALGORITHMS or ALGORITHMS[a]["task"] != body.task:
                bad(f"{a} isn't a {body.task} algorithm")
        if not 10 <= float(auto.get("time_budget_s", 600)) <= 7 * 24 * 3600:
            bad("The AutoML time budget must be at least 10 seconds")
        if (body.config.get("search") or {}).get("method", "none") != "none":
            bad("AutoML picks the algorithm itself; turn hyperparameter search off")
        spec = {"label": "AutoML", "task": body.task, "params": []}
    else:
        spec = ALGORITHMS.get(body.algorithm)
    if spec is None:
        bad(f"Unknown algorithm '{body.algorithm}'")
    if spec["task"] != body.task:
        bad(f"{spec['label']} is a {spec['task']} algorithm, not {body.task}")
    cfg = body.config
    for step in cfg.get("preprocessing") or []:
        if not isinstance(step, dict) or step.get("type") not in PREPROCESSING_STEPS:
            bad(f"Unknown preprocessing step: {step.get('type') if isinstance(step, dict) else step}")
    # Steps that add or reshape columns make new names valid; the worker checks those after running them.
    if any(isinstance(st, dict) and st.get("type") in COLUMN_MAKING_STEPS for st in cfg.get("preprocessing") or []):
        columns = []
    if body.task == "forecasting":
        _validate_forecast(cfg, columns, bad)
        return
    if cfg.get("targets"):
        _validate_multi(body, cfg, columns, bad)
        return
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
    if (cfg.get("calibration") or {}).get("method", "none") not in ("none", "sigmoid", "isotonic"):
        bad("Calibration must be none, sigmoid or isotonic")
    thr = (cfg.get("threshold") or {}).get("metric", "none")
    if thr not in ("none", "f1", "balanced_accuracy", "youden", "mcc", "accuracy"):
        bad("Threshold metric must be none, f1, balanced_accuracy, youden, mcc or accuracy")
    if (thr != "none" or (cfg.get("calibration") or {}).get("method", "none") != "none") and body.task != "classification":
        bad("Calibration and threshold tuning are for classification")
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
    method = split.get("method", "random")
    if method not in SPLIT_METHODS:
        bad(f"Split method must be one of {', '.join(SPLIT_METHODS)}")
    for key, needed in (("order_by", "time"), ("group_by", "group")):
        if method == needed:
            col = split.get(key)
            if not col:
                bad(f"Choose the column for the {needed} split")
            if columns and col not in columns:
                bad(f"Column '{col}' isn't in the dataset")
    cv = cfg.get("cv") or {}
    if cv.get("strategy", "auto") not in CV_STRATEGIES:
        bad(f"Cross-validation strategy must be one of {', '.join(CV_STRATEGIES)}")
    if cv.get("strategy") == "group" and method != "group":
        bad("Group folds need a group split, so rows of one group stay together")
    for metric in (cv.get("metric"), search.get("metric")):
        if metric and metric not in SCORING.get(body.task, []):
            bad(f"'{metric}' isn't a {body.task} metric")


def _validate_multi(body: ExperimentIn, cfg: dict, columns: list[str], bad) -> None:
    targets = cfg.get("targets")
    if body.task != "regression":
        bad("Several targets at once work for regression")
    if not isinstance(targets, list) or len(targets) < 2 or len(set(targets)) != len(targets):
        bad("Choose at least two different target columns")
    if body.algorithm == "automl" or ALGORITHMS.get(body.algorithm, {}).get("ensemble"):
        bad("AutoML and ensembles take one target; pick a single model for several targets")
    unknown = [t for t in targets if columns and t not in columns]
    if unknown:
        bad(f"Target columns not in the dataset: {', '.join(unknown[:5])}")
    for f in cfg.get("features") or []:
        if f in targets:
            bad(f"'{f}' is a target, so it can't also be a feature")
        if columns and f not in columns:
            bad(f"Unknown feature column: {f}")
    for st in cfg.get("preprocessing") or []:
        p = st.get("params") or {}
        if (st.get("type") == "encode" and p.get("method") == "target") or (
                st.get("type") == "select_features" and p.get("method", "f_test") not in ("variance", "correlation")):
            bad("With several targets, use encodings and feature selection that don't learn from the target")
        if st.get("type") == "smote":
            bad("Class balancing is for classification")
    if (cfg.get("search") or {}).get("method", "none") != "none" or int((cfg.get("cv") or {}).get("folds") or 0):
        bad("Search and cross-validation take one target; turn them off for several targets")
    if (cfg.get("split") or {}).get("method", "random") != "random":
        bad("Several targets use a random split")
    split = cfg.get("split") or {}
    test, val = float(split.get("test_size", 0.2)), float(split.get("val_size", 0.1))
    if not (0 <= test < 0.9 and 0 <= val < 0.9 and test + val < 0.9):
        bad("Test and validation shares must leave at least 10% of rows for training")


def _validate_forecast(cfg: dict, columns: list[str], bad) -> None:
    fc = cfg.get("forecast") or {}
    target, date_col = cfg.get("target"), fc.get("date_column")
    if not target:
        bad("Choose the column to forecast")
    if not date_col:
        bad("Choose the date column")
    for col in (target, date_col):
        if columns and col not in columns:
            bad(f"Column '{col}' isn't in the dataset")
    if target == date_col:
        bad("The date column and the forecast column must differ")
    try:
        h, level = int(fc.get("horizon", 12)), float(fc.get("interval", 0.9))
    except (TypeError, ValueError):
        bad("Horizon and interval must be numbers")
    if not 1 <= h <= 1000:
        bad("Horizon must be between 1 and 1000 periods")
    if not 0.5 <= level < 1:
        bad("Interval level must be between 0.5 and 0.99")
    if fc.get("frequency") and fc["frequency"] not in FORECAST_FREQS:
        bad(f"Frequency must be one of {', '.join(FORECAST_FREQS)}")
    if fc.get("aggregate", "sum") not in ("sum", "mean", "last"):
        bad("Aggregation must be sum, mean or last")
    if fc.get("season_length") is not None and not 1 <= int(fc["season_length"]) <= 366:
        bad("Season length must be between 1 and 366")
    if (cfg.get("search") or {}).get("method", "none") != "none":
        bad("Hyperparameter search isn't available for forecasting yet")
    if cfg.get("preprocessing"):
        bad("Forecasting uses the date and value columns as they are; remove the preprocessing steps")


def _validate_deep(body: ExperimentIn, version: DatasetVersion, fmt: DatasetFormat) -> None:
    def bad(msg: str):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, msg)

    cfg = body.config
    if body.task not in ("classification", "regression"):
        bad("Deep learning supports classification and regression")
    t = cfg.get("training") or {}
    if t.get("optimizer", "adamw") not in OPTIMIZERS:
        bad(f"Optimizer must be one of {', '.join(OPTIMIZERS)}")
    if body.framework == "keras" and t.get("optimizer") in TORCH_ONLY_OPTIMIZERS:
        bad(f"{t['optimizer']} is available with PyTorch only")
    if t.get("loss") and t["loss"] not in LOSSES[body.task]:
        bad(f"{t['loss']} isn't a {body.task} loss")
    if t.get("init", "default") not in INITS:
        bad(f"Weight init must be one of {', '.join(INITS)}")
    if t.get("class_weight", "none") not in ("none", "balanced"):
        bad("Class weight must be none or balanced")
    if t.get("scheduler", "none") not in SCHEDULERS:
        bad(f"Scheduler must be one of {', '.join(SCHEDULERS)}")
    if not 1 <= int(t.get("epochs", 20)) <= 10000:
        bad("Epochs must be between 1 and 10000")
    if not 1 <= int(t.get("batch_size", 64)) <= 65536:
        bad("Batch size must be between 1 and 65536")
    if not 0 < float(t.get("lr", 1e-3)) <= 10:
        bad("Learning rate must be above 0")
    split = cfg.get("split") or {}
    if float(split.get("test_size", 0.15)) + float(split.get("val_size", 0.15)) >= 0.9:
        bad("Test and validation shares must leave at least 10% for training")
    if fmt == DatasetFormat.images:
        if body.task != "classification":
            bad("Image datasets train classification models")
        img = cfg.get("image") or {}
        size, ch = int(img.get("size", 64)), int(img.get("channels", 3))
        if not 8 <= size <= 1024 or ch not in (1, 3):
            bad("Image size must be 8 to 1024 pixels with 1 or 3 channels")
        shape = [ch, size, size]
    else:
        columns = [c["name"] for c in (version.profile or {}).get("columns", [])]
        target = cfg.get("target")
        if not target:
            bad("Choose a target column")
        if columns and target not in columns:
            bad(f"Target column '{target}' isn't in the dataset")
        feats = [f for f in (cfg.get("features") or columns) if f != target]
        # Categorical columns are one-hot encoded at train time, so this width is a lower bound.
        shape = [max(1, len(feats))]
    try:
        netspec.infer(cfg.get("layers") or [], shape, 2)
    except netspec.SpecError as exc:
        bad(f"Network: {exc}")


async def _prepare_finetune(db, body: ExperimentIn, version: DatasetVersion, fmt: DatasetFormat) -> None:
    """Check a fine-tuning config, resolve the chosen cached model to its path, and test-read the data format."""
    from kerniq_api import ftformat
    from kerniq_api.models import CachedModel, JobStatus

    def bad(msg: str):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, msg)

    cfg = body.config
    errs = ftformat.validate(cfg)
    if errs:
        bad(errs[0])
    if fmt == DatasetFormat.images:
        bad("Fine-tuning trains on text data, not images")
    ref = cfg.get("base_model") or {}
    if not ref.get("cached_model_id"):
        bad("Choose a base model")
    m = await db.get(CachedModel, uuid.UUID(str(ref["cached_model_id"])))
    if m is None:
        bad("Base model not found. Add it on the Models page.")
    if m.status != JobStatus.completed:
        bad(f"The base model is {m.status.value}; wait until it's ready")
    cfg["base_model"] = {"cached_model_id": str(m.id), "path": m.path, "ref": m.ref, "source": m.source.value}
    body.task = "text_generation"
    body.algorithm = f"{cfg.get('method', 'sft')}-{cfg.get('technique', 'lora')}"
    data = cfg.get("data") or {}
    try:
        rows = await run_in_threadpool(ftformat.preview_rows, version.storage_path, fmt.value)
        ftformat.convert(rows, data.get("format", "auto"), data.get("columns"), cfg.get("method", "sft"), data.get("system_prompt", ""))
    except (ftformat.FormatError, ValueError) as exc:
        bad(f"Dataset: {exc}")
    if not 0 <= float(data.get("eval_size", 0.1)) < 0.5:
        bad("The evaluation share must be between 0 and 0.5")


async def _launch(db, exp: Experiment) -> None:
    """Queue the job. If the queue can't be reached, the experiment fails visibly."""
    exp.status = RunStatus.queued
    exp.queued_at = datetime.now(UTC)
    exp.message = "Waiting for a worker"
    await db.commit()
    try:
        args = (str(exp.id), exp.framework) + (((exp.config or {}).get("environment"),) if exp.framework == Framework.python else ())
        exp.task_id = await run_in_threadpool(jobs.enqueue_training, *args)
    except Exception as exc:  # noqa: BLE001
        exp.status = RunStatus.failed
        exp.message = "Failed"
        exp.error = f"Could not reach the job queue: {exc}"[:2000]
        exp.finished_at = datetime.now(UTC)
    await db.commit()
    await db.refresh(exp)


async def _dataset_for(db, project: Project, body: ExperimentIn) -> tuple[Dataset, DatasetVersion, list[str]]:
    if not body.dataset_id:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Choose a dataset")
    ds = await db.get(Dataset, body.dataset_id)
    if ds is None or ds.project_id != project.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found in this project")
    q = select(DatasetVersion).where(DatasetVersion.dataset_id == ds.id)
    q = q.where(DatasetVersion.version == body.dataset_version) if body.dataset_version else \
        q.order_by(DatasetVersion.version.desc()).limit(1)
    version = await db.scalar(q)
    if version is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset version not found")
    return ds, version, [c["name"] for c in (version.profile or {}).get("columns", [])]


def _deep_io(cfg: dict, task: str, version: DatasetVersion, fmt: DatasetFormat) -> tuple[list[int], int]:
    """Input shape and output count, worked out the way the engines' data preparation does (from a bounded sample)."""
    if fmt == DatasetFormat.images:
        img = cfg.get("image") or {}
        classes = (version.profile or {}).get("classes") or {}
        return [int(img.get("channels", 3)), int(img.get("size", 64)), int(img.get("size", 64))], max(2, len(classes))
    import numpy as np

    from kerniq_api import eda

    table, _, _ = eda.load_sample(Path(version.storage_path), fmt)
    target = cfg.get("target")
    feats = [c for c in (cfg.get("features") or table.column_names) if c != target and c in table.column_names]
    width = 0
    for c in feats:
        col = table.column(c)
        if eda.is_numeric(col):
            width += 1
        else:
            width += min(50, len({str(v) if v is not None else "nan" for v in col.to_pylist()}))
    n_out = 1
    if task == "classification" and target in table.column_names:
        n_out = len(np.unique([str(v) for v in table.column(target).to_pylist() if v is not None]))
    return [max(1, width)], max(n_out, 1)


def _code_for(framework: Framework, task: str, cfg: dict, version: DatasetVersion | None, fmt: DatasetFormat | None,
              input_shape: list[int] | None = None, n_out: int | None = None) -> dict:
    from kerniq_api import codegen, codegen_deep

    name = (version.original_filename if version else None) or "data.csv"
    if framework == Framework.sklearn:
        return {"filename": "train_sklearn.py", "code": codegen.classic_script(cfg, name), "config": cfg}
    if input_shape is None:
        input_shape, n_out = _deep_io(cfg, task, version, fmt)
    gen = codegen_deep.torch_script if framework == Framework.pytorch else codegen_deep.keras_script
    try:
        code = gen(cfg, input_shape, int(n_out or 1), name)
    except netspec.SpecError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return {"filename": f"train_{framework.value}.py", "code": code, "config": cfg, "input_shape": input_shape}


@router.post("/projects/{project_id}/code")
async def setup_code(project_id: uuid.UUID, body: ExperimentIn, db: DB, user: CurrentUser) -> dict:
    """A standalone Python script for the setup on screen (validated the same way as Start training)."""
    project = await require_project(db, project_id, user)
    ds, version, columns = await _dataset_for(db, project, body)
    if body.framework == Framework.sklearn:
        _validate_classic(body, columns)
        body.config["preprocessing"] = await steptables.resolve(db, project.id, body.config.get("preprocessing") or [])
    elif body.framework in (Framework.pytorch, Framework.keras):
        _validate_deep(body, version, ds.format)
    else:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Code export covers scikit-learn, PyTorch and Keras setups")
    cfg = {"task": body.task, "algorithm": body.algorithm, "seed": 42, **body.config}
    return await run_in_threadpool(_code_for, body.framework, body.task, cfg, version, ds.format)


@router.get("/experiments/{experiment_id}/code")
async def experiment_code(experiment_id: uuid.UUID, db: DB, user: CurrentUser) -> dict:
    """The script for a saved run; deep runs use the input shape the run actually trained with."""
    exp = await get_experiment(db, experiment_id, user)
    if exp.framework not in (Framework.sklearn, Framework.pytorch, Framework.keras):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Code export covers scikit-learn, PyTorch and Keras runs")
    version = await db.scalar(select(DatasetVersion).where(DatasetVersion.dataset_id == exp.dataset_id,
                                                           DatasetVersion.version == exp.dataset_version)) if exp.dataset_id else None
    ds = await db.get(Dataset, exp.dataset_id) if exp.dataset_id else None
    res = exp.results or {}
    shape = res.get("input_shape")
    n_out = (len(res["classes"]) if res.get("classes") else 1) if shape else None
    if exp.framework != Framework.sklearn and shape is None and version is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "The run's dataset is gone, so its input shape is unknown")
    return await run_in_threadpool(_code_for, exp.framework, exp.task, exp.config, version, ds.format if ds else None, shape, n_out)


@router.post("/projects/{project_id}/experiments", response_model=ExperimentOut, status_code=201)
async def create_experiment(project_id: uuid.UUID, body: ExperimentIn, db: DB, user: CurrentUser,
                            launch: bool = True) -> Experiment:
    project = await require_project(db, project_id, user)
    if body.framework not in AVAILABLE_FRAMEWORKS:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            f"The {body.framework.value} engine isn't available yet")
    ds, version, columns = await _dataset_for(db, project, body)
    res = body.config.get("resources") or {}
    if not (str(res.get("device", "auto")) in ("auto", "cpu") or str(res.get("device")).isdigit()):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Device must be auto, cpu or a GPU number")
    if not 0 <= float(res.get("min_free_gb") or 0) <= 4096:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Free GPU memory to wait for must be between 0 and 4096 GB")
    if body.framework == Framework.sklearn:
        _validate_classic(body, columns)
        body.config["preprocessing"] = await steptables.resolve(db, project.id, body.config.get("preprocessing") or [])
    elif body.framework == Framework.finetune:
        await _prepare_finetune(db, body, version, ds.format)
    else:
        _validate_deep(body, version, ds.format)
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


@router.post("/experiments/{experiment_id}/pause", response_model=ExperimentDetail)
async def pause_experiment(experiment_id: uuid.UUID, db: DB, user: CurrentUser) -> Experiment:
    """Deep learning runs stop after the current epoch and keep their checkpoint."""
    exp = await get_experiment(db, experiment_id, user)
    if exp.framework not in DEEP:
        raise HTTPException(status.HTTP_409_CONFLICT, "Only deep learning runs can be paused")
    if exp.status not in (RunStatus.preparing, RunStatus.running):
        raise HTTPException(status.HTTP_409_CONFLICT, f"Experiment is {exp.status.value}, not running")
    exp.status = RunStatus.paused
    exp.message = "Pausing after this epoch"
    await db.commit()
    await db.refresh(exp)
    return exp


@router.post("/experiments/{experiment_id}/resume", response_model=ExperimentDetail)
async def resume_experiment(experiment_id: uuid.UUID, db: DB, user: CurrentUser) -> Experiment:
    """Queue the run again; the engine continues from its last checkpoint."""
    exp = await get_experiment(db, experiment_id, user)
    if exp.status != RunStatus.paused:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Experiment is {exp.status.value}, not paused")
    exp.error = ""
    await _launch(db, exp)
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
async def download_artifact(artifact_id: uuid.UUID, db: DB, user: CurrentUser):
    art = await _artifact(db, artifact_id, user)
    path = Path(art.path)
    exp = await db.get(Experiment, art.experiment_id)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in exp.name)[:60] or "model"
    if path.is_dir():  # Hugging Face model folders (adapters, merged models) download as one zip
        return StreamingResponse(_zip_stream(path), media_type="application/zip",
                                 headers={"Content-Disposition": f'attachment; filename="{safe}-{art.format}.zip"'})
    if not path.is_file():
        raise HTTPException(status.HTTP_410_GONE, "The artifact file is missing on disk")
    return FileResponse(path, filename=f"{safe}{path.suffix}", media_type="application/octet-stream")


class _Pipe:
    """A write-only file that hands what's written to a generator (zipfile supports unseekable output)."""

    def __init__(self):
        self.chunks: list[bytes] = []

    def write(self, b) -> int:
        self.chunks.append(bytes(b))
        return len(b)

    def flush(self) -> None:
        pass


def _zip_stream(folder: Path):
    import zipfile

    pipe = _Pipe()
    with zipfile.ZipFile(pipe, "w", zipfile.ZIP_STORED) as zf:  # weights don't compress; storing is fast
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                with zf.open(f.relative_to(folder).as_posix(), "w", force_zip64=True) as dst, f.open("rb") as src:
                    while chunk := src.read(1 << 20):
                        dst.write(chunk)
                        yield from pipe.chunks
                        pipe.chunks.clear()
            yield from pipe.chunks
            pipe.chunks.clear()
    yield from pipe.chunks


@router.post("/artifacts/{artifact_id}/export", response_model=ArtifactOut)
async def export_artifact(artifact_id: uuid.UUID, body: ExportIn, db: DB, user: CurrentUser) -> Artifact:
    art = await _artifact(db, artifact_id, user)
    if art.format in FINETUNE_FORMATS:
        if body.format not in FINETUNE_FORMATS[art.format]:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                f"Fine-tuned models export to {', '.join(sorted(FINETUNE_FORMATS[art.format]))}, not {body.format}")
        try:  # merging and converting a large model takes a while
            res = await run_in_threadpool(jobs.run_sync, "kerniq.finetune.export", [str(art.id), body.format, body.outtype], "finetune", 3600)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Export failed: {exc}"[:500]) from None
        return await db.get(Artifact, uuid.UUID(res["artifact_id"]))
    if art.format not in MODEL_FORMATS:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Exports start from the trained model artifact")
    queue, prefix, formats = MODEL_FORMATS[art.format]
    if body.format not in formats:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            f"{art.format} models export to {', '.join(sorted(formats))}, not {body.format}")
    try:
        res = await run_in_threadpool(jobs.run_sync, f"{prefix}.export", [str(art.id), body.format], queue, 600)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Export failed: {exc}"[:500]) from None
    return await db.get(Artifact, uuid.UUID(res["artifact_id"]))


@router.post("/experiments/{experiment_id}/predict")
async def predict(experiment_id: uuid.UUID, body: PredictIn, db: DB, user: CurrentUser) -> dict:
    exp = await get_experiment(db, experiment_id, user)
    art = await _model_artifact(db, exp)
    queue, prefix, _ = MODEL_FORMATS[art.format]
    try:
        args = [art.path, body.rows, True] if body.explain and art.format == "joblib" else [art.path, body.rows]
        return await run_in_threadpool(jobs.run_sync, f"{prefix}.predict", args, queue, 90 if body.explain else 60)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Prediction failed: {exc}"[:500]) from None


async def _model_artifact(db, exp: Experiment) -> Artifact:
    if exp.status != RunStatus.completed:
        raise HTTPException(status.HTTP_409_CONFLICT, "Only completed runs can make predictions")
    art = await db.scalar(select(Artifact).where(Artifact.experiment_id == exp.id, Artifact.format.in_(list(MODEL_FORMATS))))
    if art is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This run has no saved model")
    return art


@router.post("/experiments/{experiment_id}/predict-image")
async def predict_image(experiment_id: uuid.UUID, db: DB, user: CurrentUser, file: Annotated[UploadFile, File()]) -> dict:
    exp = await get_experiment(db, experiment_id, user)
    art = await _model_artifact(db, exp)
    if art.format not in ("pt", "keras"):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Image prediction needs a deep learning model")
    data = await file.read(10 * 1024 * 1024 + 1)
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "Images up to 10 MB")
    queue, prefix, _ = MODEL_FORMATS[art.format]
    try:
        return await run_in_threadpool(jobs.run_sync, f"{prefix}.predict_image", [art.path, base64.b64encode(data).decode()], queue, 60)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Prediction failed: {exc}"[:500]) from None
