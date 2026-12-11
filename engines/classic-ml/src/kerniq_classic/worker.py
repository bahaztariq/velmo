"""Celery worker for the classic ML engine. Start with:

    celery -A kerniq_classic.worker worker -Q classic -c 2
"""

from __future__ import annotations

import math
import uuid
from pathlib import Path

import pandas as pd
from sqlalchemy import select

from kerniq_api import fetchers, scriptrun  # noqa: F401 - SQL and S3 imports and Code Studio scripts run here too
from kerniq_api.jobs import celery_app
from kerniq_api.models import Artifact, ArtifactKind
from kerniq_api.runtime import session
from kerniq_classic import export as exporters
from kerniq_classic import train as training
from kerniq_classic.data import load_frame
from kerniq_classic.preprocess import FeaturePipeline, apply_row_steps

PREVIEW_ROWS = 20_000


def _jsonable(df: pd.DataFrame, n: int = 20) -> dict:
    head = df.head(n).astype(object).where(df.head(n).notna(), None)
    rows = []
    for rec in head.to_dict("records"):
        rows.append({k: (None if isinstance(v, float) and not math.isfinite(v) else (v.item() if hasattr(v, "item") else v))
                     for k, v in rec.items()})
    return {"columns": [str(c) for c in df.columns], "rows": rows, "shape": list(df.shape)}


@celery_app.task(name="kerniq.train", bind=True, acks_late=True)
def train_task(self, experiment_id: str) -> None:
    training.task_handler(experiment_id, self.request.id or "")


@celery_app.task(name="kerniq.classic.preview")
def preview(dataset_path: str, fmt: str, steps: list[dict], task: str | None = None, target: str | None = None) -> dict:
    """Show what a preprocessing pipeline does to a sample, without training anything."""
    df = load_frame(Path(dataset_path), fmt, max_rows=PREVIEW_ROWS)
    before = _jsonable(df)
    out = apply_row_steps(df, steps)
    y = out.pop(target) if target and target in out.columns else None
    pipe = FeaturePipeline(steps, task).fit(out, y)
    after = pipe.transform(out)
    if y is not None:
        after[target] = y.values
    return {"before": before, "after": _jsonable(after), "sampled": len(df) >= PREVIEW_ROWS,
            "missing_after": int(after.isna().sum().sum())}


@celery_app.task(name="kerniq.classic.predict")
def predict(model_path: str, rows: list[dict]) -> dict:
    import joblib

    bundle = joblib.load(model_path)
    df = pd.DataFrame(rows)
    out = {"predictions": bundle.predict(df)}
    proba = bundle.predict_proba(df)
    if proba is not None:
        out["probabilities"] = proba
    return out


@celery_app.task(name="kerniq.classic.export")
def export(artifact_id: str, fmt: str) -> dict:
    """Convert a saved joblib model to pickle or ONNX and register the new artifact."""
    with session() as s:
        src = s.get(Artifact, uuid.UUID(artifact_id))
        if src is None or src.format != "joblib":
            raise ValueError("Export starts from a joblib model artifact")
        existing = s.scalar(select(Artifact).where(Artifact.experiment_id == src.experiment_id, Artifact.format == fmt))
        if existing:
            return {"artifact_id": str(existing.id), "format": fmt}
        model_path, exp_id = Path(src.path), src.experiment_id
    meta: dict = {"source": artifact_id}
    if fmt == "pickle":
        out = exporters.to_pickle(model_path, model_path.with_suffix(".pkl"))
    elif fmt == "onnx":
        out, extra = exporters.to_onnx(model_path, model_path.with_suffix(".onnx"))
        meta.update(extra, note="Inputs are the preprocessed features listed in 'inputs'.")
    else:
        raise ValueError(f"Unsupported export format: {fmt}")
    with session() as s:
        a = Artifact(experiment_id=exp_id, kind=ArtifactKind.model, format=fmt, path=str(out),
                     size_bytes=out.stat().st_size, meta=meta)
        s.add(a)
        s.commit()
        return {"artifact_id": str(a.id), "format": fmt}
