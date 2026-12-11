"""Code Studio: saved Python scripts per project, run on an engine worker (never in the API), with live logs."""

import uuid
from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select

from kerniq_api import scriptrun
from kerniq_api.deps import DB, CurrentUser, require_project
from kerniq_api.jobs import ENVIRONMENTS
from kerniq_api.models import (
    Artifact,
    ArtifactKind,
    Dataset,
    Experiment,
    Framework,
    RunStatus,
    Script,
)
from kerniq_api.routers.experiments import _launch, get_experiment
from kerniq_api.schemas import ExperimentOut

router = APIRouter(tags=["code studio"])

TEMPLATES = {
    "explore": {
        "label": "Explore a dataset",
        "environment": "classic",
        "code": '''import kerniq

df = kerniq.load_dataset()  # the attached dataset, as a pandas DataFrame
print(df.shape)
print(df.dtypes)
print(df.describe(include="all").T)
print("Missing values per column:")
print(df.isna().sum())
''',
    },
    "train_sklearn": {
        "label": "Train a scikit-learn model",
        "environment": "classic",
        "code": '''import joblib
import kerniq
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "target"  # change to your label column

df = kerniq.load_dataset()
X, y = df.drop(columns=[TARGET]), df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

pre = make_column_transformer(
    (StandardScaler(), make_column_selector(dtype_include="number")),
    (OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
)
model = make_pipeline(pre, RandomForestClassifier(n_estimators=300, random_state=42))
model.fit(X_train, y_train)  # preprocessing is fitted on the training rows only

pred = model.predict(X_test)
kerniq.log_metric("accuracy", accuracy_score(y_test, pred))
kerniq.log_metric("f1_macro", f1_score(y_test, pred, average="macro"))
joblib.dump(model, kerniq.output_path("model.joblib"))
print("Saved model.joblib")
''',
    },
    "plot": {
        "label": "Save a chart",
        "environment": "classic",
        "code": '''import kerniq
import matplotlib.pyplot as plt
import seaborn as sns

df = kerniq.load_dataset()
numeric = df.select_dtypes("number")
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
ax.set_title("Correlation between numeric columns")
fig.tight_layout()
fig.savefig(kerniq.output_path("correlation.png"), dpi=150)
print("Saved correlation.png")
''',
    },
    "torch_loop": {
        "label": "PyTorch training loop",
        "environment": "torch",
        "code": '''import kerniq
import torch
from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

df = kerniq.load_dataset()
TARGET = "target"  # change to your numeric label column
X = torch.tensor(df.drop(columns=[TARGET]).select_dtypes("number").values, dtype=torch.float32)
y = torch.tensor(df[TARGET].values, dtype=torch.float32).unsqueeze(1)
X = (X - X.mean(0)) / (X.std(0) + 1e-8)

model = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Linear(64, 1)).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
X, y = X.to(device), y.to(device)
for epoch in range(50):
    opt.zero_grad()
    loss = nn.functional.mse_loss(model(X), y)
    loss.backward()
    opt.step()
    kerniq.log_metric("train_loss", loss.item(), step=epoch)
torch.save(model.state_dict(), kerniq.output_path("model.pt"))
''',
    },
    "blank": {"label": "Blank script", "environment": "classic", "code": "import kerniq\n\n"},
}


class ScriptIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    code: str = Field(default="", max_length=500_000)
    environment: str = "classic"
    dataset_ids: list[uuid.UUID] = Field(default_factory=list, max_length=10)
    timeout_s: int = Field(default=600, ge=5, le=7 * 24 * 3600)
    memory_gb: float = Field(default=4.0, ge=0.25, le=1024)
    packages: list[str] = Field(default_factory=list, max_length=30)

    @field_validator("packages")
    @classmethod
    def _requirements(cls, v: list[str]) -> list[str]:
        from kerniq_api.scriptrun import check_requirement

        return [check_requirement(p) for p in v if p.strip()]


class ScriptOut(ScriptIn):
    model_config = {"from_attributes": True}
    id: uuid.UUID
    project_id: uuid.UUID
    updated_at: datetime


@router.get("/code/catalog")
async def code_catalog(_: CurrentUser) -> dict:
    return {"environments": {k: {"queue": q, "label": label} for k, (q, label) in ENVIRONMENTS.items()},
            "templates": TEMPLATES}


async def _check(db, project_id: uuid.UUID, body: ScriptIn) -> None:
    if body.environment not in ENVIRONMENTS:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Environment must be one of {', '.join(ENVIRONMENTS)}")
    for d in body.dataset_ids:
        ds = await db.get(Dataset, d)
        if ds is None or ds.project_id != project_id:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Attach datasets from this project only")


@router.get("/projects/{project_id}/scripts", response_model=list[ScriptOut])
async def list_scripts(project_id: uuid.UUID, db: DB, user: CurrentUser) -> list[Script]:
    await require_project(db, project_id, user)
    return list(await db.scalars(select(Script).where(Script.project_id == project_id).order_by(Script.updated_at.desc())))


@router.post("/projects/{project_id}/scripts", response_model=ScriptOut, status_code=201)
async def create_script(project_id: uuid.UUID, body: ScriptIn, db: DB, user: CurrentUser) -> Script:
    await require_project(db, project_id, user)
    await _check(db, project_id, body)
    s = Script(project_id=project_id, created_by=user.id, **{**body.model_dump(), "dataset_ids": [str(d) for d in body.dataset_ids]})
    db.add(s)
    await db.commit()
    await db.refresh(s)
    return s


async def _script(db, script_id: uuid.UUID, user) -> Script:
    s = await db.get(Script, script_id)
    if s is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Script not found")
    await require_project(db, s.project_id, user)
    return s


@router.put("/scripts/{script_id}", response_model=ScriptOut)
async def update_script(script_id: uuid.UUID, body: ScriptIn, db: DB, user: CurrentUser) -> Script:
    s = await _script(db, script_id, user)
    await _check(db, s.project_id, body)
    for k, v in body.model_dump().items():
        setattr(s, k, [str(d) for d in v] if k == "dataset_ids" else v)
    s.updated_at = datetime.now(UTC)
    await db.commit()
    await db.refresh(s)
    return s


@router.delete("/scripts/{script_id}", status_code=204)
async def delete_script(script_id: uuid.UUID, db: DB, user: CurrentUser) -> None:
    s = await _script(db, script_id, user)
    await db.delete(s)
    await db.commit()


@router.post("/scripts/{script_id}/run", response_model=ExperimentOut, status_code=201)
async def run_script(script_id: uuid.UUID, db: DB, user: CurrentUser) -> Experiment:
    """Snapshot the script as it is now and queue it on its environment's worker."""
    s = await _script(db, script_id, user)
    if not s.code.strip():
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The script is empty")
    exp = Experiment(project_id=s.project_id, name=s.name, framework=Framework.python, task="script", algorithm=s.environment,
                     dataset_id=uuid.UUID(s.dataset_ids[0]) if s.dataset_ids else None,
                     config={"script_id": str(s.id), "code": s.code, "environment": s.environment, "datasets": s.dataset_ids,
                             "timeout_s": s.timeout_s, "memory_gb": s.memory_gb, "packages": s.packages or []},
                     tags=["script"], created_by=user.id)
    db.add(exp)
    await db.flush()
    await _launch(db, exp)
    return exp


@router.get("/scripts/{script_id}/runs", response_model=list[ExperimentOut])
async def script_runs(script_id: uuid.UUID, db: DB, user: CurrentUser) -> list[Experiment]:
    s = await _script(db, script_id, user)
    rows = await db.scalars(select(Experiment).where(Experiment.project_id == s.project_id, Experiment.framework == Framework.python)
                            .order_by(Experiment.created_at.desc()).limit(200))
    return [e for e in rows if (e.config or {}).get("script_id") == str(s.id)][:30]


@router.get("/experiments/{experiment_id}/log")
async def run_log(experiment_id: uuid.UUID, db: DB, user: CurrentUser, offset: int = 0) -> dict:
    """Follow a script's output: call again with the returned offset until done is true."""
    from kerniq_api.config import get_settings

    exp = await get_experiment(db, experiment_id, user)
    path = get_settings().data_dir / "artifacts" / "experiments" / str(exp.project_id) / str(exp.id) / "run.log"
    text, nxt = await run_in_threadpool(scriptrun.read_log, Path(path), max(0, offset))
    done = exp.status in (RunStatus.completed, RunStatus.failed, RunStatus.cancelled) and nxt >= (path.stat().st_size if path.exists() else 0)
    files = []
    if exp.status == RunStatus.completed:
        files = [{"id": str(a.id), "name": (a.meta or {}).get("name"), "size_bytes": a.size_bytes}
                 for a in await db.scalars(select(Artifact).where(Artifact.experiment_id == exp.id, Artifact.kind == ArtifactKind.report))]
    return {"text": text, "offset": nxt, "done": done, "status": exp.status.value, "error": exp.error, "files": files}
