"""Celery worker for the PyTorch engine:  celery -A kerniq_torch.worker worker -Q torch -c 1"""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sqlalchemy import select

from kerniq_api import scriptrun  # noqa: F401 - Code Studio scripts run in this environment too
from kerniq_api.jobs import celery_app
from kerniq_api.models import Artifact, ArtifactKind
from kerniq_api.runtime import session
from kerniq_torch import train as training
from kerniq_torch.export import EXPORTERS


@celery_app.task(name="kerniq.train", bind=True, acks_late=True)
def train_task(self, experiment_id: str) -> None:
    training.task_handler(experiment_id, self.request.id or "")


@celery_app.task(name="kerniq.torch.export")
def export(artifact_id: str, fmt: str) -> dict:
    if fmt not in EXPORTERS:
        raise ValueError(f"Unsupported export format: {fmt}")
    with session() as s:
        src = s.get(Artifact, uuid.UUID(artifact_id))
        if src is None or src.format != "pt":
            raise ValueError("Export starts from the .pt model artifact")
        existing = s.scalar(select(Artifact).where(Artifact.experiment_id == src.experiment_id, Artifact.format == fmt))
        if existing:
            return {"artifact_id": str(existing.id), "format": fmt}
        model_path, exp_id = Path(src.path), src.experiment_id
    fn, suffix = EXPORTERS[fmt]
    out = fn(model_path, model_path.with_name("model" + suffix))
    with session() as s:
        a = Artifact(experiment_id=exp_id, kind=ArtifactKind.export, format=fmt, path=str(out), size_bytes=out.stat().st_size,
                     meta={"source": artifact_id})
        s.add(a)
        s.commit()
        return {"artifact_id": str(a.id), "format": fmt}


@celery_app.task(name="kerniq.torch.predict")
def predict(model_path: str, rows: list[dict]) -> dict:
    model, bundle = training.load_bundle(Path(model_path))
    meta = bundle["meta"]
    if meta["input"] != "tabular":
        raise ValueError("Use image upload to test image models")
    X = torch.from_numpy(meta["prep"].transform(pd.DataFrame(rows)[meta["features"]]))
    with torch.no_grad():
        out = model(X)
    if bundle["task"] == "classification":
        proba = torch.softmax(out, -1).numpy()
        return {"predictions": [meta["classes"][i] for i in proba.argmax(1)],
                "probabilities": [dict(zip(meta["classes"], map(float, p), strict=True)) for p in proba]}
    return {"predictions": (out.squeeze(-1).numpy() * meta["y_std"] + meta["y_mean"]).astype(float).tolist()}


@celery_app.task(name="kerniq.torch.predict_image")
def predict_image(model_path: str, image_b64: str) -> dict:
    import base64
    import io

    from PIL import Image

    from kerniq_torch.data import ZipImages

    model, bundle = training.load_bundle(Path(model_path))
    meta = bundle["meta"]
    img_cfg = meta["image"]
    img = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("L" if img_cfg["channels"] == 1 else "RGB")
    img = img.resize((img_cfg["size"], img_cfg["size"]))
    x = ZipImages(Path("/dev/null"), [], [], img_cfg["size"], img_cfg["channels"]).tensor(img)[None]
    with torch.no_grad():
        proba = torch.softmax(model(x), -1)[0].numpy()
    order = np.argsort(proba)[::-1][:5]
    return {"predictions": [meta["classes"][order[0]]], "probabilities": [{meta["classes"][i]: float(proba[i]) for i in order}]}
