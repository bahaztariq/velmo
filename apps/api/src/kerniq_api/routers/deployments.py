"""Model deployment: a REST endpoint per deployed run, guarded by its own API key, plus a downloadable
server bundle (FastAPI app + Dockerfile) that runs the same model anywhere Docker runs.

The hosted endpoint is served by Kerniq: the API checks the key and hands the request to the engine
worker that trained the model, the same way the "Try the model" box does. The API itself never loads models.
"""

import hashlib
import io
import json
import secrets
import time
import uuid
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
from fastapi import APIRouter, Header, HTTPException, Query, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from kerniq_api import eda, jobs
from kerniq_api.deps import DB, CurrentUser, require_project
from kerniq_api.models import (
    Artifact,
    Dataset,
    Deployment,
    DeploymentRequest,
    Experiment,
    Framework,
    RunStatus,
)
from kerniq_api.profiling import TABULAR
from kerniq_api.routers.experiments import MODEL_FORMATS, get_experiment

router = APIRouter(tags=["deployments"])

SERVABLE = {**{k: v[:2] for k, v in MODEL_FORMATS.items()}, "hf-adapter": ("finetune", "kerniq.finetune"), "hf": ("finetune", "kerniq.finetune")}
ENGINE_IMAGE = {"joblib": "worker-classic", "pt": "worker-torch", "keras": "worker-keras", "hf-adapter": "worker-finetune", "hf": "worker-finetune"}


class DeploymentIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class DeploymentOut(BaseModel):
    model_config = {"from_attributes": True}
    id: uuid.UUID
    project_id: uuid.UUID
    experiment_id: uuid.UUID
    name: str
    status: str
    key_prefix: str
    requests: int
    last_used_at: datetime | None
    created_at: datetime
    rate_limit: int | None = None


class DeploymentCreated(DeploymentOut):
    api_key: str  # shown once


class StatusIn(BaseModel):
    status: str = Field(pattern="^(active|stopped)$")


class ServeIn(BaseModel):
    rows: list[dict] | None = Field(default=None, max_length=1000)
    messages: list[dict] | None = Field(default=None, max_length=50)
    image_base64: str | None = Field(default=None, max_length=14_000_000)
    max_new_tokens: int = Field(default=200, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0, le=2)


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _new_key() -> tuple[str, str, str]:
    key = "kq_" + secrets.token_urlsafe(32)
    return key, _hash(key), key[:10]


async def _model_of(db, exp: Experiment) -> Artifact:
    if exp.status != RunStatus.completed:
        raise HTTPException(status.HTTP_409_CONFLICT, "Only completed runs can be deployed")
    art = await db.scalar(select(Artifact).where(Artifact.experiment_id == exp.id, Artifact.format.in_(list(SERVABLE))))
    if art is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This run has no saved model to deploy")
    return art


@router.post("/experiments/{experiment_id}/deployments", response_model=DeploymentCreated, status_code=201)
async def create_deployment(experiment_id: uuid.UUID, body: DeploymentIn, db: DB, user: CurrentUser) -> dict:
    exp = await get_experiment(db, experiment_id, user)
    await _model_of(db, exp)
    key, digest, prefix = _new_key()
    d = Deployment(project_id=exp.project_id, experiment_id=exp.id, name=body.name, status="active", api_key_hash=digest,
                   key_prefix=prefix, created_by=user.id)
    db.add(d)
    await db.commit()
    await db.refresh(d)
    return {**DeploymentOut.model_validate(d).model_dump(), "api_key": key}


@router.get("/projects/{project_id}/deployments", response_model=list[DeploymentOut])
async def list_deployments(project_id: uuid.UUID, db: DB, user: CurrentUser) -> list[Deployment]:
    await require_project(db, project_id, user)
    return list(await db.scalars(select(Deployment).where(Deployment.project_id == project_id).order_by(Deployment.created_at.desc())))


async def _deployment(db, deployment_id: uuid.UUID, user) -> Deployment:
    d = await db.get(Deployment, deployment_id)
    if d is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Deployment not found")
    await require_project(db, d.project_id, user)
    return d


@router.patch("/deployments/{deployment_id}", response_model=DeploymentOut)
async def set_status(deployment_id: uuid.UUID, body: StatusIn, db: DB, user: CurrentUser) -> Deployment:
    d = await _deployment(db, deployment_id, user)
    d.status = body.status
    await db.commit()
    await db.refresh(d)
    return d


@router.post("/deployments/{deployment_id}/rotate-key", response_model=DeploymentCreated)
async def rotate_key(deployment_id: uuid.UUID, db: DB, user: CurrentUser) -> dict:
    d = await _deployment(db, deployment_id, user)
    key, d.api_key_hash, d.key_prefix = _new_key()
    await db.commit()
    await db.refresh(d)
    return {**DeploymentOut.model_validate(d).model_dump(), "api_key": key}


@router.delete("/deployments/{deployment_id}", status_code=204)
async def delete_deployment(deployment_id: uuid.UUID, db: DB, user: CurrentUser) -> None:
    d = await _deployment(db, deployment_id, user)
    await db.delete(d)
    await db.commit()


# ------------------------------------------------------------------ the public endpoint (API key, no login)

async def _log(db, d: Deployment, started: float, code: int, rows: list | None, error: str = "") -> None:
    sample = []
    if rows:
        try:  # keep a few input rows for drift checks, if they are small
            sample = rows[:20] if len(json.dumps(rows[:20], default=str)) < 20_000 else []
        except (TypeError, ValueError):
            sample = []
    db.add(DeploymentRequest(deployment_id=d.id, status=code, latency_ms=(time.perf_counter() - started) * 1000,
                             rows=len(rows or []), error=error[:300], sample=sample))
    await db.commit()


@router.post("/serve/{deployment_id}/predict")
async def serve(deployment_id: uuid.UUID, body: ServeIn, db: DB, response: Response, authorization: str = Header(default=""),
                x_api_key: str = Header(default="")) -> dict:
    key = x_api_key or (authorization[7:] if authorization.lower().startswith("bearer ") else "")
    d = await db.get(Deployment, deployment_id)
    # Same answer for an unknown deployment and a wrong key, so ids can't be probed.
    if d is None or not key or not secrets.compare_digest(_hash(key), d.api_key_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid deployment or API key")
    if d.status != "active":
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "This deployment is stopped")
    started = time.perf_counter()
    if d.rate_limit:
        since = datetime.now(UTC) - timedelta(seconds=60)
        recent = await db.scalar(select(func.count()).select_from(DeploymentRequest).where(
            DeploymentRequest.deployment_id == d.id, DeploymentRequest.created_at >= since, DeploymentRequest.status != 429))
        if (recent or 0) >= d.rate_limit:
            await _log(db, d, started, 429, None, "rate limited")
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, f"Over {d.rate_limit} requests a minute for this key; try again shortly",
                                headers={"Retry-After": "60"})
    exp = await db.get(Experiment, d.experiment_id)
    art = await _model_of(db, exp)
    queue, prefix = SERVABLE[art.format]
    if art.format in ("hf-adapter", "hf"):
        if not body.messages:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, 'Send {"messages": [{"role": "user", "content": "..."}]}')
        base = (art.meta or {}).get("base_model")
        model, adapter = (base, art.path) if art.format == "hf-adapter" else (art.path, None)
        msgs = [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in body.messages]
        name, args, timeout = f"{prefix}.generate", [model, adapter, msgs, body.max_new_tokens, body.temperature], 300
    elif body.image_base64:
        if art.format not in ("pt", "keras"):
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "This model takes rows, not images")
        name, args, timeout = f"{prefix}.predict_image", [art.path, body.image_base64], 60
    else:
        if not body.rows:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, 'Send {"rows": [{"column": value, ...}]}')
        name, args, timeout = f"{prefix}.predict", [art.path, body.rows], 60
    rows = body.rows if name.endswith(".predict") else None
    try:
        out = await run_in_threadpool(jobs.run_sync, name, args, queue, timeout)
    except Exception as exc:  # noqa: BLE001
        msg = f"Prediction failed: {exc}"[:500]
        await _log(db, d, started, 422, rows, msg)
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, msg) from None
    d.requests += 1
    d.last_used_at = datetime.now(UTC)
    await _log(db, d, started, 200, rows)
    if d.rate_limit:
        response.headers["X-RateLimit-Limit"] = str(d.rate_limit)
    return out


class LimitIn(BaseModel):
    rate_limit: int | None = Field(default=None, ge=1, le=100_000)


@router.put("/deployments/{deployment_id}/rate-limit", response_model=DeploymentOut)
async def set_rate_limit(deployment_id: uuid.UUID, body: LimitIn, db: DB, user: CurrentUser) -> Deployment:
    """Requests per minute for this deployment's key; null turns the limit off."""
    d = await _deployment(db, deployment_id, user)
    d.rate_limit = body.rate_limit
    await db.commit()
    await db.refresh(d)
    return d


def _pct(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


@router.get("/deployments/{deployment_id}/monitoring")
async def monitoring(deployment_id: uuid.UUID, db: DB, user: CurrentUser, hours: int = Query(24, ge=1, le=24 * 30)) -> dict:
    """Traffic, errors and latency over time, and how served inputs compare with the training data."""
    d = await _deployment(db, deployment_id, user)
    since = datetime.now(UTC) - timedelta(hours=hours)
    reqs = list(await db.scalars(select(DeploymentRequest).where(DeploymentRequest.deployment_id == d.id, DeploymentRequest.created_at >= since)
                                 .order_by(DeploymentRequest.created_at)))
    step = 3600 if hours <= 48 else 86400
    buckets: dict[int, dict] = {}
    for r in reqs:
        t = r.created_at if r.created_at.tzinfo else r.created_at.replace(tzinfo=UTC)
        b = buckets.setdefault(int(t.timestamp()) // step * step, {"ok": 0, "errors": 0, "limited": 0, "lat": []})
        if r.status == 429:
            b["limited"] += 1
        elif r.status >= 400:
            b["errors"] += 1
        else:
            b["ok"] += 1
            b["lat"].append(r.latency_ms)
    series = [{"time": datetime.fromtimestamp(k, UTC).isoformat(), "ok": v["ok"], "errors": v["errors"], "limited": v["limited"],
               "p50_ms": _pct(v["lat"], 50), "p95_ms": _pct(v["lat"], 95)} for k, v in sorted(buckets.items())]
    ok_lat = [r.latency_ms for r in reqs if r.status < 400]
    errors = [r for r in reqs if 400 <= r.status != 429]
    totals = {"requests": len(reqs), "errors": len(errors), "limited": sum(r.status == 429 for r in reqs),
              "p50_ms": _pct(ok_lat, 50), "p95_ms": _pct(ok_lat, 95), "rows": sum(r.rows for r in reqs if r.status < 400)}
    recent_errors = [{"time": r.created_at.isoformat(), "error": r.error} for r in errors[-5:]][::-1]
    return {"hours": hours, "bucket_seconds": step, "rate_limit": d.rate_limit, "series": series, "totals": totals,
            "recent_errors": recent_errors, "drift": await _input_drift(db, d)}


async def _input_drift(db, d: Deployment) -> dict:
    """PSI of served inputs (the last 2,000 sampled rows) against the rows the model was trained on."""
    exp = await db.get(Experiment, d.experiment_id)
    feats = (exp.results or {}).get("features_in") or []
    rows = []
    for (sample,) in (await db.execute(select(DeploymentRequest.sample).where(
            DeploymentRequest.deployment_id == d.id, DeploymentRequest.status == 200).order_by(DeploymentRequest.created_at.desc()).limit(400))):
        rows.extend(sample or [])
        if len(rows) >= 2000:
            break
    if not feats or exp.dataset_id is None:
        return {"available": False, "reason": "Drift checks work for models trained on a table"}
    if len(rows) < 30:
        return {"available": False, "reason": f"{len(rows)} served rows so far; drift needs at least 30"}
    ds = await db.get(Dataset, exp.dataset_id)
    v = next((x for x in ds.versions if x.version == exp.dataset_version), None) if ds else None
    if v is None or ds.format not in TABULAR:
        return {"available": False, "reason": "The training dataset is gone or isn't a table"}
    base, _, _ = await run_in_threadpool(eda.load_sample, Path(v.storage_path), ds.format)
    keep = [c for c in feats if c in base.column_names]
    served = pa.Table.from_pylist([{c: r.get(c) for c in keep} for r in rows])
    res = await run_in_threadpool(eda.drift, base.select(keep), served)
    return {"available": True, "served_rows": len(rows), "training_version": v.version, **res}


# ------------------------------------------------------------------ standalone bundle

SERVE_PY = '''"""Standalone server for the Kerniq model "{name}". Generated by Kerniq.

    docker build -t {slug} .
    docker run -p 8080:8080 -e API_KEY=change-me {slug}
    curl -X POST localhost:8080/predict -H "Authorization: Bearer change-me" -H "Content-Type: application/json" -d @example.json
"""

import os
import secrets

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

MODEL = "/model/{model_file}"
API_KEY = os.environ.get("API_KEY", "")
app = FastAPI(title="{name}")


class In(BaseModel):
    rows: list[dict] | None = None
    messages: list[dict] | None = None
    image_base64: str | None = None
    max_new_tokens: int = 200
    temperature: float = 0.7


@app.get("/health")
def health():
    return {{"ok": True}}


@app.post("/predict")
def predict(body: In, authorization: str = Header(default="")):
    if API_KEY and not secrets.compare_digest(authorization.removeprefix("Bearer "), API_KEY):
        raise HTTPException(401, "Invalid API key")
{body}
'''

BODIES = {
    "joblib": '''    from kerniq_classic.worker import predict as run
    return run(MODEL, body.rows or [])''',
    "pt": '''    from kerniq_torch.worker import predict as run, predict_image
    return predict_image(MODEL, body.image_base64) if body.image_base64 else run(MODEL, body.rows or [])''',
    "keras": '''    from kerniq_keras.worker import predict as run, predict_image
    return predict_image(MODEL, body.image_base64) if body.image_base64 else run(MODEL, body.rows or [])''',
    "hf-adapter": '''    from kerniq_finetune.worker import generate
    return generate("/base", MODEL, body.messages or [], body.max_new_tokens, body.temperature)''',
    "hf": '''    from kerniq_finetune.worker import generate
    return generate(MODEL, None, body.messages or [], body.max_new_tokens, body.temperature)''',
}


def _bundle(d: Deployment, exp: Experiment, art: Artifact, version: str) -> bytes:
    slug = "".join(ch if ch.isalnum() else "-" for ch in d.name.lower()).strip("-")[:40] or "kerniq-model"
    src = Path(art.path)
    model_file = src.name
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("serve.py", SERVE_PY.format(name=d.name, slug=slug, model_file=model_file, body=BODIES[art.format]))
        base_copy = ""
        if art.format == "hf-adapter":
            base_copy = "# The adapter needs its base model: put the base model folder next to this file as ./base\nCOPY base /base\n"
        z.writestr("Dockerfile", f"""# Uses the Kerniq engine image that trained this model, so preprocessing and model classes match exactly.
FROM kerniq/{ENGINE_IMAGE[art.format]}:{version}
COPY {model_file} /model/{model_file}
{base_copy}COPY serve.py /srv/serve.py
WORKDIR /srv
ENV KERNIQ_REDIS_URL=redis://127.0.0.1:1/0
EXPOSE 8080
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8080"]
""")
        features = (exp.results or {}).get("features_in") or []
        example = ('{"messages": [{"role": "user", "content": "Hello"}]}' if art.format in ("hf", "hf-adapter")
                   else '{"rows": [' + "{" + ", ".join(f'"{f}": null' for f in features) + "}]}")
        z.writestr("example.json", example + "\n")
        z.writestr("README.md", f"""# {d.name}

Model from the Kerniq run "{exp.name}" ({exp.framework.value}, {exp.algorithm}).

```bash
docker build -t {slug} .
docker run -p 8080:8080 -e API_KEY=choose-a-secret {slug}
curl -X POST localhost:8080/predict -H "Authorization: Bearer choose-a-secret" \\
     -H "Content-Type: application/json" -d @example.json
```

Inputs use the original column names; the saved model applies the run's preprocessing itself.
""")
        if src.is_dir():
            for f in sorted(src.rglob("*")):
                if f.is_file():
                    z.write(f, f"{model_file}/{f.relative_to(src).as_posix()}")
        else:
            z.write(src, model_file)
    return buf.getvalue()


@router.get("/deployments/{deployment_id}/bundle")
async def bundle(deployment_id: uuid.UUID, db: DB, user: CurrentUser) -> StreamingResponse:
    from kerniq_api.config import get_settings

    d = await _deployment(db, deployment_id, user)
    exp = await db.get(Experiment, d.experiment_id)
    art = await _model_of(db, exp)
    if not Path(art.path).exists():
        raise HTTPException(status.HTTP_410_GONE, "The model file is missing on disk")
    data = await run_in_threadpool(_bundle, d, exp, art, get_settings().version or "dev")
    return StreamingResponse(iter([data]), media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="{d.name.replace(chr(34), "")[:60]}-server.zip"'})


@router.get("/deployments/{deployment_id}/snippets")
async def snippets(deployment_id: uuid.UUID, db: DB, user: CurrentUser) -> dict:
    """Ready-to-paste client code for the hosted endpoint (the key is left as a placeholder)."""
    d = await _deployment(db, deployment_id, user)
    exp = await db.get(Experiment, d.experiment_id)
    chat = exp.framework == Framework.finetune
    features = (exp.results or {}).get("features_in") or []
    payload = '{"messages": [{"role": "user", "content": "Hello"}]}' if chat else \
        '{"rows": [{' + ", ".join(f'"{f}": null' for f in features[:12]) + "}]}"
    path = f"/api/serve/{d.id}/predict"
    return {
        "path": path,
        "payload": payload,
        "curl": f"curl -X POST \"$KERNIQ_URL{path}\" \\\n  -H \"Authorization: Bearer $KERNIQ_KEY\" \\\n  -H \"Content-Type: application/json\" \\\n  -d '{payload}'",
        "python": f'import os, requests\n\nr = requests.post(os.environ["KERNIQ_URL"] + "{path}",\n                  headers={{"Authorization": "Bearer " + os.environ["KERNIQ_KEY"]}},\n                  json={payload.replace("null", "None")})\nr.raise_for_status()\nprint(r.json())',
        "javascript": f'const r = await fetch(`${{process.env.KERNIQ_URL}}{path}`, {{\n  method: "POST",\n  headers: {{ Authorization: `Bearer ${{process.env.KERNIQ_KEY}}`, "Content-Type": "application/json" }},\n  body: JSON.stringify({payload}),\n}});\nconsole.log(await r.json());',
    }
