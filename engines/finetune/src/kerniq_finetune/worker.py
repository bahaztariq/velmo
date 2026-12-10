"""Celery worker for fine-tuning:  celery -A kerniq_finetune.worker worker -Q finetune -c 1"""

from __future__ import annotations

import shutil
import uuid
from functools import lru_cache
from pathlib import Path

from sqlalchemy import select

from kerniq_api import scriptrun  # noqa: F401 - Code Studio scripts run in this environment too
from kerniq_api.jobs import celery_app
from kerniq_api.models import Artifact, ArtifactKind, CachedModel, JobStatus
from kerniq_api.runtime import session
from kerniq_finetune import export as exporters
from kerniq_finetune import models
from kerniq_finetune import train as training


@celery_app.task(name="kerniq.train", bind=True, acks_late=True)
def train_task(self, experiment_id: str) -> None:
    training.task_handler(experiment_id, self.request.id or "")


def _set(model_id: str, **values) -> None:
    with session() as s:
        m = s.get(CachedModel, uuid.UUID(model_id))
        for k, v in values.items():
            setattr(m, k, v)
        s.commit()


@celery_app.task(name="kerniq.finetune.download", acks_late=True)
def download(model_id: str) -> None:
    """Download a Hugging Face model into the cache (or inspect a local folder) and record what it is."""
    with session() as s:
        m = s.get(CachedModel, uuid.UUID(model_id))
        source, ref, revision, path = m.source.value, m.ref, m.revision, m.path
    _set(model_id, status=JobStatus.running, message="Downloading" if source == "huggingface" else "Inspecting")
    try:
        p = models.download(ref, revision) if source == "huggingface" else Path(path)
        info = models.inspect(p)
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        _set(model_id, status=JobStatus.completed, path=str(p), size_bytes=size, meta=info,
             message="Ready" if info["causal_lm"] else "Downloaded, but it isn't a text-generation model, so fine-tuning may not work")
    except Exception as exc:  # noqa: BLE001 - the message is shown on the Models page
        _set(model_id, status=JobStatus.failed, message=f"{type(exc).__name__}: {exc}"[:2000])


@lru_cache(maxsize=2)
def _chat_model(base: str, adapter: str | None):
    tok = models.load_tokenizer(adapter or base)
    return models.load_for_chat(base, adapter), tok


@celery_app.task(name="kerniq.finetune.generate")
def generate(base: str, adapter: str | None, messages: list[dict], max_new_tokens: int = 200, temperature: float = 0.7) -> dict:
    model, tok = _chat_model(base, adapter)
    return {"output": models.generate(model, tok, messages, max_new_tokens, temperature)}


@celery_app.task(name="kerniq.finetune.export")
def export(artifact_id: str, fmt: str, outtype: str = "f16") -> dict:
    with session() as s:
        src = s.get(Artifact, uuid.UUID(artifact_id))
        if src is None or src.format not in ("hf-adapter", "hf"):
            raise ValueError("Export starts from the fine-tuned model")
        key = fmt if fmt != "gguf" else f"gguf-{outtype}"
        existing = s.scalar(select(Artifact).where(Artifact.experiment_id == src.experiment_id, Artifact.format == key))
        if existing:
            return {"artifact_id": str(existing.id), "format": key}
        path, exp_id, meta, src_fmt = Path(src.path), src.experiment_id, dict(src.meta or {}), src.format
    out_dir = path.parent
    if fmt == "merged":
        if src_fmt != "hf-adapter":
            raise ValueError("This run trained all weights; its model is already a full model")
        out = exporters.merged(path, meta["base_model"], out_dir / "merged")
    elif fmt == "gguf":
        full = path if src_fmt == "hf" else out_dir / "merged"
        if not full.exists():
            exporters.merged(path, meta["base_model"], full)
        out = exporters.gguf(full, out_dir / f"model-{outtype}.gguf", outtype)
    else:
        raise ValueError(f"Unsupported export format: {fmt}")
    size = out.stat().st_size if out.is_file() else sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    with session() as s:
        a = Artifact(experiment_id=exp_id, kind=ArtifactKind.export, format=key, path=str(out), size_bytes=size, meta={"from": artifact_id})
        s.add(a)
        s.commit()
        return {"artifact_id": str(a.id), "format": key}


@celery_app.task(name="kerniq.finetune.remove")
def remove(path: str) -> None:
    """Delete a cached model's files (only inside the Kerniq models cache)."""
    p = Path(path).resolve()
    root = models.cache_dir().resolve()
    if root not in p.parents:
        return
    while p.parent != root:  # snapshots/<rev> -> the whole models--org--name folder, blobs included
        p = p.parent
    shutil.rmtree(p, ignore_errors=True)
