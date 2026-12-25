"""Celery worker for the classic ML engine. Start with:

    celery -A velmo_classic.worker worker -Q classic -c 2
    celery -A velmo_classic.worker worker -Q classic-quick -c 2   # previews, exports and predictions
"""

from __future__ import annotations

import math
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from sqlalchemy import select

from velmo_api import fetchers, scriptrun  # noqa: F401 - SQL and S3 imports and Code Studio scripts run here too
from velmo_api.jobs import celery_app
from velmo_api.models import Artifact, ArtifactKind
from velmo_api.runtime import session
from velmo_classic import export as exporters
from velmo_classic import train as training
from velmo_classic.data import load_frame
from velmo_classic.preprocess import clean_frame

PREVIEW_ROWS = 20_000


def _cell(v):
    """One table cell as plain JSON."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, (list, tuple, dict, set, np.ndarray)):
        return str(v.tolist() if isinstance(v, np.ndarray) else v)[:200]
    if v is None or v is pd.NaT or v is pd.NA or (isinstance(v, float) and not math.isfinite(v)):
        return None
    if isinstance(v, pd.Timestamp):
        return str(v).removesuffix(" 00:00:00")
    return v if isinstance(v, (str, int, float, bool)) else str(v)[:200]


def _jsonable(df: pd.DataFrame, n: int = 20) -> dict:
    cols = [str(c) for c in df.columns]
    rows = [{c: _cell(v) for c, v in zip(cols, rec, strict=True)} for rec in df.head(n).itertuples(index=False, name=None)]
    return {"columns": cols, "rows": rows, "shape": list(df.shape)}


@celery_app.task(name="velmo.train", bind=True, acks_late=True)
def train_task(self, experiment_id: str) -> None:
    training.task_handler(experiment_id, self.request.id or "")


@celery_app.task(name="velmo.classic.preview")
def preview(dataset_path: str, fmt: str, steps: list[dict], target: str | None = None) -> dict:
    """Show what a preprocessing pipeline does to a sample, without training anything."""
    df = load_frame(Path(dataset_path), fmt, max_rows=PREVIEW_ROWS)
    before = _jsonable(df)
    after, skipped = clean_frame(df, steps, target)
    return {"before": before, "after": _jsonable(after), "sampled": len(df) >= PREVIEW_ROWS,
            "missing_after": int(after.isna().sum().sum()), "skipped": skipped}


@celery_app.task(name="velmo.classic.clean_file")
def clean_file(dataset_path: str, fmt: str, steps: list[dict], target: str | None, out_path: str, out_fmt: str) -> dict:
    """Run a preprocessing pipeline over a whole dataset and write the result as CSV or Parquet."""
    out, skipped = clean_frame(load_frame(Path(dataset_path), fmt), steps, target)
    if out.empty:
        raise ValueError("These steps leave no rows or columns to save")
    out.columns = [str(c) for c in out.columns]
    if out_fmt == "csv":
        out.to_csv(out_path, index=False)
    else:
        for c in [c for c in out.columns if pd.api.types.is_object_dtype(out[c])]:
            try:
                pa.array(out[c], from_pandas=True)
            except (pa.ArrowInvalid, pa.ArrowTypeError):  # numbers and text mixed in one column
                out[c] = out[c].map(str, na_action="ignore")
        out.to_parquet(out_path, index=False)
    return {"rows": len(out), "columns": out.shape[1], "skipped": skipped}


@celery_app.task(name="velmo.classic.predict")
def predict(model_path: str, rows: list[dict], explain: bool = False) -> dict:
    import joblib

    bundle = joblib.load(model_path)
    df = pd.DataFrame(rows)
    out = {"predictions": bundle.predict(df)}
    proba = bundle.predict_proba(df)
    if proba is not None:
        out["probabilities"] = proba
    if explain:
        from velmo_classic.insights import explain_rows

        out["explanations"] = explain_rows(bundle, df)
    return out


@celery_app.task(name="velmo.classic.predict_file")
def predict_file(model_path: str, in_path: str, fmt: str, out_path: str, chunk: int = 50_000) -> dict:
    """Predict every row of a table and write it back with prediction (and probability) columns."""
    import joblib
    import pyarrow.parquet as pq

    bundle = joblib.load(model_path)
    df = load_frame(Path(in_path), fmt)
    taken = {"prediction", *[c for c in df.columns if str(c).startswith(("probability_", "prediction_"))]} & set(map(str, df.columns))
    if taken:
        raise ValueError(f"The input already has column(s) {', '.join(sorted(taken))}; rename them first")
    writer, rows = None, 0
    try:
        for start in range(0, len(df), chunk):
            part = df.iloc[start:start + chunk].reset_index(drop=True)
            res = part.copy()
            pred = bundle.predict(part)
            if pred and isinstance(pred[0], dict):  # several targets: one prediction column per target
                for t in pred[0]:
                    res[f"prediction_{t}"] = [p[t] for p in pred]
            else:
                res["prediction"] = [p if not isinstance(p, list) else str(p) for p in pred]
            proba = bundle.predict_proba(part)
            if proba:
                for cls in proba[0]:
                    res[f"probability_{cls}"] = [p[cls] for p in proba]
            table = pa.Table.from_pandas(res, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema)
            writer.write_table(table.cast(writer.schema, safe=False))
            rows += len(part)
    finally:
        if writer:
            writer.close()
    if writer is None:
        df.assign(prediction=pd.Series(dtype=object)).to_parquet(out_path, index=False)
    return {"rows": rows}


@celery_app.task(name="velmo.classic.export")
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
