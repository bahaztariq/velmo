"""Celery worker for the Keras engine:  celery -A velmo_keras.worker worker -Q tensorflow -c 1"""

from __future__ import annotations

import pickle
import uuid
from pathlib import Path

import keras
import numpy as np
import pandas as pd
from sqlalchemy import select

from velmo_api import scriptrun  # noqa: F401 - Code Studio scripts run in this environment too
from velmo_api.jobs import celery_app
from velmo_api.models import Artifact, ArtifactKind
from velmo_api.runtime import session
from velmo_keras import train as training


@celery_app.task(name="velmo.train", bind=True, acks_late=True)
def train_task(self, experiment_id: str) -> None:
    training.task_handler(experiment_id, self.request.id or "")


@celery_app.task(name="velmo.keras.export")
def export(artifact_id: str, fmt: str) -> dict:
    if fmt != "savedmodel":
        raise ValueError(f"Unsupported export format: {fmt}")
    with session() as s:
        src = s.get(Artifact, uuid.UUID(artifact_id))
        if src is None or src.format != "keras":
            raise ValueError("Export starts from the .keras model artifact")
        existing = s.scalar(select(Artifact).where(Artifact.experiment_id == src.experiment_id, Artifact.format == fmt))
        if existing:
            return {"artifact_id": str(existing.id), "format": fmt}
        path, exp_id = Path(src.path), src.experiment_id
    out = path.with_name("savedmodel")
    keras.models.load_model(path).export(str(out))
    import shutil

    archive = Path(shutil.make_archive(str(out), "zip", out))
    with session() as s:
        a = Artifact(experiment_id=exp_id, kind=ArtifactKind.export, format=fmt, path=str(archive), size_bytes=archive.stat().st_size,
                     meta={"source": artifact_id, "note": "TensorFlow SavedModel, zipped"})
        s.add(a)
        s.commit()
        return {"artifact_id": str(a.id), "format": fmt}


def _meta(path: Path) -> dict:
    """What was saved next to the model at training time (kerniq_meta.pkl for models from before the rename)."""
    f = path.parent / "velmo_meta.pkl"
    return pickle.loads((f if f.exists() else path.parent / "kerniq_meta.pkl").read_bytes())


@celery_app.task(name="velmo.keras.predict")
def predict(model_path: str, rows: list[dict]) -> dict:
    path = Path(model_path)
    info = _meta(path)
    meta = info["meta"]
    if meta["input"] != "tabular":
        raise ValueError("Use image upload to test image models")
    model = keras.models.load_model(path)
    out = model.predict(meta["prep"].transform(pd.DataFrame(rows)[meta["features"]]), verbose=0)
    if info["task"] == "classification":
        proba = keras.ops.convert_to_numpy(keras.ops.softmax(out, axis=-1))
        return {"predictions": [meta["classes"][i] for i in np.argmax(proba, 1)],
                "probabilities": [dict(zip(meta["classes"], map(float, p), strict=True)) for p in proba]}
    return {"predictions": (out.squeeze(-1) * meta["y_std"] + meta["y_mean"]).astype(float).tolist()}


@celery_app.task(name="velmo.keras.predict_image")
def predict_image(model_path: str, image_b64: str) -> dict:
    import base64
    import io

    from PIL import Image

    from velmo_keras.data import image_array

    path = Path(model_path)
    meta = _meta(path)["meta"]
    if meta["input"] != "image":
        raise ValueError("This model was trained on a table, not images")
    size, ch = meta["image"]["size"], meta["image"]["channels"]
    img = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("L" if ch == 1 else "RGB").resize((size, size))
    x = image_array(img, ch)[None]
    proba = keras.ops.convert_to_numpy(keras.ops.softmax(keras.models.load_model(path).predict(x, verbose=0), axis=-1))[0]
    order = np.argsort(proba)[::-1][:5]
    return {"predictions": [meta["classes"][order[0]]], "probabilities": [{meta["classes"][i]: float(proba[i]) for i in order}]}
