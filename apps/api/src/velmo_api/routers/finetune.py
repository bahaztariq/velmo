"""Fine-tuning: the model cache (Hugging Face downloads and local folders), dataset format previews,
memory checks, and chatting with a fine-tuned model. Training itself runs on the fine-tuning worker."""

import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sqlalchemy import select

from velmo_api import ftformat, gpu, jobs
from velmo_api.config import get_settings
from velmo_api.deps import DB, CurrentUser, require_project
from velmo_api.models import (
    Artifact,
    CachedModel,
    Dataset,
    DatasetVersion,
    Experiment,
    Framework,
    JobStatus,
    ModelSource,
    RunStatus,
)
from velmo_api.routers.experiments import get_experiment

router = APIRouter(tags=["fine-tuning"])

REPO_ID = r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"


def models_root() -> Path:
    return get_settings().data_dir / "models"


def local_root() -> Path:
    """Where people put their own model folders to import (~/.velmo/models/local on the host)."""
    return models_root() / "local"


class ModelOut(BaseModel):
    model_config = {"from_attributes": True}
    id: uuid.UUID
    source: ModelSource
    ref: str
    revision: str
    path: str
    size_bytes: int
    status: JobStatus
    message: str
    meta: dict


class DownloadIn(BaseModel):
    repo_id: str = Field(pattern=REPO_ID, max_length=300)
    revision: str = Field(default="", max_length=100, pattern=r"^[A-Za-z0-9._/-]*$")


class LocalIn(BaseModel):
    folder: str = Field(min_length=1, max_length=300)


class PreviewIn(BaseModel):
    dataset_id: uuid.UUID
    method: str = "sft"
    format: str = "auto"
    columns: dict[str, str] | None = None
    system_prompt: str = Field(default="", max_length=4000)


class CheckIn(BaseModel):
    model_id: uuid.UUID
    technique: str = "lora"
    backend: str = "transformers"
    max_length: int = Field(default=1024, ge=32, le=131072)
    batch_size: int = Field(default=2, ge=1, le=1024)


class ChatIn(BaseModel):
    messages: list[dict] = Field(min_length=1, max_length=50)
    max_new_tokens: int = Field(default=200, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0, le=2)
    base_only: bool = False  # answer with the base model, to compare


@router.get("/catalog/finetune")
async def finetune_catalog() -> dict:
    return {"methods": ftformat.METHODS, "techniques": ftformat.TECHNIQUES, "backends": ftformat.BACKENDS,
            "formats": ftformat.FORMATS, "training": ftformat.TRAINING_DEFAULTS, "lora": ftformat.LORA_DEFAULTS,
            "optimizers": ftformat.OPTIMIZERS, "gpu_only_optimizers": sorted(ftformat.GPU_ONLY_OPTIMIZERS),
            "schedulers": ftformat.SCHEDULERS, "dpo_losses": ftformat.DPO_LOSSES,
            "gguf_types": ["f16", "bf16", "q8_0", "f32"]}


@router.get("/models", response_model=list[ModelOut])
async def list_models(db: DB, user: CurrentUser) -> list[CachedModel]:
    return list(await db.scalars(select(CachedModel).order_by(CachedModel.created_at.desc())))


async def _queue_download(db, m: CachedModel) -> CachedModel:
    m.status, m.message = JobStatus.queued, "Waiting for the fine-tuning worker"
    await db.commit()
    try:
        await run_in_threadpool(lambda: jobs.celery_app.send_task("velmo.finetune.download", args=[str(m.id)], queue="finetune"))
    except Exception as exc:  # noqa: BLE001
        m.status, m.message = JobStatus.failed, f"Could not reach the job queue: {exc}"[:2000]
        await db.commit()
    await db.refresh(m)
    return m


@router.post("/models/huggingface", response_model=ModelOut, status_code=201)
async def download_model(body: DownloadIn, db: DB, user: CurrentUser) -> CachedModel:
    existing = await db.scalar(select(CachedModel).where(CachedModel.source == ModelSource.huggingface,
                                                         CachedModel.ref == body.repo_id, CachedModel.revision == body.revision))
    if existing and existing.status != JobStatus.failed:
        raise HTTPException(status.HTTP_409_CONFLICT, f"{body.repo_id} is already {existing.status.value}")
    m = existing or CachedModel(source=ModelSource.huggingface, ref=body.repo_id, revision=body.revision, created_by=user.id)
    db.add(m)
    await db.flush()
    return await _queue_download(db, m)


@router.get("/models/local-folders")
async def local_folders(user: CurrentUser) -> dict:
    """Folders under the local models directory that look like a Hugging Face model (they have a config.json)."""
    root = local_root()
    found = sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "config.json").exists()) if root.is_dir() else []
    return {"root": str(root), "host_hint": f"{get_settings().host_home}/models/local", "folders": found}


@router.post("/models/local", response_model=ModelOut, status_code=201)
async def import_local(body: LocalIn, db: DB, user: CurrentUser) -> CachedModel:
    root = local_root().resolve()
    p = (root / body.folder).resolve()
    if root not in p.parents:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Pick a folder inside the local models directory")
    if not (p / "config.json").exists():
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"{body.folder} has no config.json, so it isn't a Hugging Face model folder")
    if await db.scalar(select(CachedModel).where(CachedModel.source == ModelSource.local, CachedModel.path == str(p))):
        raise HTTPException(status.HTTP_409_CONFLICT, f"{body.folder} is already imported")
    m = CachedModel(source=ModelSource.local, ref=body.folder, path=str(p), created_by=user.id)
    db.add(m)
    await db.flush()
    return await _queue_download(db, m)


async def _model(db, model_id: uuid.UUID) -> CachedModel:
    m = await db.get(CachedModel, model_id)
    if m is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Model not found")
    return m


@router.post("/models/{model_id}/retry", response_model=ModelOut)
async def retry_model(model_id: uuid.UUID, db: DB, user: CurrentUser) -> CachedModel:
    m = await _model(db, model_id)
    if m.status != JobStatus.failed:
        raise HTTPException(status.HTTP_409_CONFLICT, f"The model is {m.status.value}")
    return await _queue_download(db, m)


@router.delete("/models/{model_id}", status_code=204)
async def delete_model(model_id: uuid.UUID, db: DB, user: CurrentUser) -> None:
    m = await _model(db, model_id)
    if m.created_by != user.id and not user.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only whoever added the model, or an admin, can remove it")
    if m.status in (JobStatus.queued, JobStatus.running):
        raise HTTPException(status.HTTP_409_CONFLICT, "Wait for the download to finish first")
    if m.source == ModelSource.huggingface and m.path:  # local folders belong to the user, so they stay on disk
        try:
            await run_in_threadpool(lambda: jobs.celery_app.send_task("velmo.finetune.remove", args=[m.path], queue="finetune"))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"Could not reach the fine-tuning worker: {exc}"[:500]) from None
    await db.delete(m)
    await db.commit()


@router.post("/projects/{project_id}/finetune/preview")
async def preview_dataset(project_id: uuid.UUID, body: PreviewIn, db: DB, user: CurrentUser) -> dict:
    """How the first rows of a dataset will look to the trainer, or why they can't be used."""
    project = await require_project(db, project_id, user)
    ds = await db.get(Dataset, body.dataset_id)
    if ds is None or ds.project_id != project.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found in this project")
    version = await db.scalar(select(DatasetVersion).where(DatasetVersion.dataset_id == ds.id)
                              .order_by(DatasetVersion.version.desc()).limit(1))
    try:
        rows = await run_in_threadpool(ftformat.preview_rows, version.storage_path, ds.format.value)
        fmt, records, skipped = ftformat.convert(rows, body.format, body.columns, body.method, body.system_prompt)
    except (ftformat.FormatError, ValueError, KeyError) as exc:
        return {"ok": False, "error": str(exc), "columns": list(rows[0].keys()) if "rows" in locals() and rows else []}
    return {"ok": True, "format": fmt, "columns": list(rows[0].keys()), "rows_read": len(rows), "skipped": skipped,
            "records": records[:5], "rows_total": (version.profile or {}).get("rows")}


@router.post("/finetune/check")
async def check(body: CheckIn, db: DB, user: CurrentUser) -> dict:
    """Will this model fit and run here? Architecture, memory estimate against the GPUs, hardware needs."""
    m = await _model(db, body.model_id)
    meta = m.meta or {}
    problems, warnings = [], []
    if m.status != JobStatus.completed:
        problems.append(f"The model is {m.status.value}, not ready")
    if meta and not meta.get("causal_lm", True):
        problems.append(f"{', '.join(meta.get('architectures') or ['This model'])} isn't a text-generation model")
    if meta.get("vision"):
        warnings.append("This is a vision-language model; only its text side is fine-tuned here")
    gpus = await run_in_threadpool(gpu.sample) or []
    if body.technique == "qlora" and not gpus:
        problems.append("QLoRA needs an NVIDIA GPU, and none was found on this server")
    if body.backend == "unsloth" and not gpus:
        problems.append("Unsloth needs an NVIDIA GPU, and none was found on this server")
    ctx = meta.get("context_length")
    if ctx and body.max_length > ctx:
        warnings.append(f"Max length {body.max_length} is beyond the model's context of {ctx} tokens")
    params = meta.get("params")
    need = ftformat.memory_estimate_gb(params / 1e9, body.technique, body.max_length, body.batch_size) if params else None
    best = max((g["memory_total_mb"] or 0 for g in gpus), default=0) / 1024
    if need and gpus and need > best:
        problems.append(f"About {need} GB is needed, and the largest GPU has {best:.0f} GB. Try QLoRA, a smaller batch or a shorter max length.")
    if need and not gpus:
        warnings.append("No GPU: training runs on the CPU, which only suits small models (under about 1B parameters)")
    if params is None:
        warnings.append("The parameter count is unknown, so memory can't be estimated")
    return {"ok": not problems, "problems": problems, "warnings": warnings, "estimate_gb": need, "params": params,
            "architectures": meta.get("architectures"), "context_length": ctx,
            "gpus": [{"name": g["name"], "memory_total_mb": g["memory_total_mb"], "memory_used_mb": g["memory_used_mb"]} for g in gpus]}


@router.post("/experiments/{experiment_id}/chat")
async def chat(experiment_id: uuid.UUID, body: ChatIn, db: DB, user: CurrentUser) -> dict:
    exp: Experiment = await get_experiment(db, experiment_id, user)
    if exp.framework != Framework.finetune:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Chat works with fine-tuning runs")
    if exp.status != RunStatus.completed:
        raise HTTPException(status.HTTP_409_CONFLICT, "Chat opens once the run has completed")
    art = await db.scalar(select(Artifact).where(Artifact.experiment_id == exp.id, Artifact.format.in_(["hf-adapter", "hf"])))
    if art is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This run has no saved model")
    base = (art.meta or {}).get("base_model") or ((exp.config or {}).get("base_model") or {}).get("path")
    if body.base_only:
        model, adapter = base, None
    else:
        model, adapter = (base, art.path) if art.format == "hf-adapter" else (art.path, None)
    msgs = [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in body.messages]
    try:
        return await run_in_threadpool(jobs.run_sync, "velmo.finetune.generate",
                                       [model, adapter, msgs, body.max_new_tokens, body.temperature], "finetune", 300)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Generation failed: {exc}"[:500]) from None
