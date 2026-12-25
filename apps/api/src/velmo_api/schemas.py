"""Request and response models."""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from velmo_api.models import (
    ArtifactKind,
    DatasetFormat,
    Framework,
    ProjectCategory,
    ProjectStatus,
    RunStatus,
    WorkspaceRole,
)


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ---- auth
class RegisterIn(BaseModel):
    email: EmailStr
    name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=8, max_length=256)


class LoginIn(BaseModel):
    email: EmailStr
    password: str
    code: str | None = Field(default=None, max_length=32, description="Authenticator or recovery code, when two-factor sign-in is on")


class UserOut(ORM):
    id: uuid.UUID
    email: str
    name: str
    is_admin: bool
    totp_enabled: bool = False
    created_at: datetime


class SetupStatus(BaseModel):
    needs_setup: bool
    allow_signup: bool


# ---- workspaces
class WorkspaceIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)


class WorkspacePatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)


class WorkspaceOut(ORM):
    id: uuid.UUID
    name: str
    description: str
    created_at: datetime
    role: WorkspaceRole | None = None


class MemberIn(BaseModel):
    email: EmailStr
    role: WorkspaceRole = WorkspaceRole.member


class MemberOut(ORM):
    user: UserOut
    role: WorkspaceRole
    created_at: datetime


class WorkspaceOverview(BaseModel):
    projects: int
    active_projects: int
    archived_projects: int
    datasets: int
    dataset_bytes: int
    members: int


# ---- projects
class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=5000)
    category: ProjectCategory
    workflow: Literal["classic", "neural", "finetune", "automl"] | None = None


class ProjectPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=5000)
    category: ProjectCategory | None = None
    settings: dict | None = None


class ProjectOut(ORM):
    id: uuid.UUID
    workspace_id: uuid.UUID
    name: str
    description: str
    category: ProjectCategory
    status: ProjectStatus
    settings: dict
    created_at: datetime
    updated_at: datetime
    dataset_count: int = 0


# ---- datasets
class DatasetVersionOut(ORM):
    id: uuid.UUID
    version: int
    original_filename: str
    size_bytes: int
    sha256: str
    row_count: int | None
    profile: dict
    created_at: datetime


class DatasetOut(ORM):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    description: str
    format: DatasetFormat
    created_at: datetime
    updated_at: datetime
    versions: list[DatasetVersionOut]


class DatasetPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=5000)


class Preview(BaseModel):
    columns: list[str]
    rows: list[list]
    offset: int
    limit: int
    total: int | None


# ---- experiments
class ExperimentIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    framework: Framework = Framework.sklearn
    task: str = Field(max_length=50)
    algorithm: str = Field(max_length=100)
    dataset_id: uuid.UUID | None = None
    dataset_version: int | None = None
    config: dict = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


class ExperimentOut(ORM):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    framework: Framework
    task: str
    algorithm: str
    dataset_id: uuid.UUID | None
    dataset_version: int | None
    config: dict
    status: RunStatus
    progress: float
    message: str
    error: str
    metrics: dict
    hardware: dict
    worker: str
    parent_id: uuid.UUID | None
    tags: list
    queued_at: datetime | None
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime
    created_by: uuid.UUID


class ExperimentDetail(ExperimentOut):
    results: dict


class ExperimentPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    tags: list[str] | None = None


class ArtifactOut(ORM):
    id: uuid.UUID
    experiment_id: uuid.UUID
    kind: ArtifactKind
    format: str
    size_bytes: int
    meta: dict
    created_at: datetime


class ExportIn(BaseModel):
    format: str = Field(pattern="^(pickle|onnx|torchscript|safetensors|savedmodel|merged|gguf)$")
    outtype: str = Field(default="f16", pattern="^(f16|bf16|q8_0|f32)$")  # GGUF only


class PredictIn(BaseModel):
    rows: list[dict] = Field(min_length=1, max_length=1000)
    explain: bool = Field(default=False, description="Classic models: add each row's top feature contributions (SHAP)")


# ---- preprocessing pipelines
class PipelineIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    dataset_id: uuid.UUID | None = None
    steps: list[dict] = Field(default_factory=list)
    graph: dict = Field(default_factory=dict)


class PipelineOut(ORM):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    dataset_id: uuid.UUID | None
    steps: list
    graph: dict
    updated_at: datetime


class PipelinePreviewIn(BaseModel):
    dataset_id: uuid.UUID
    version: int | None = None
    steps: list[dict] = Field(default_factory=list)
    task: str | None = None
    target: str | None = None


class PipelineExportIn(PipelinePreviewIn):
    format: Literal["csv", "parquet"] = "csv"


class PipelineDatasetIn(PipelinePreviewIn):
    name: str = Field(min_length=1, max_length=200)


class NotificationOut(ORM):
    id: uuid.UUID
    kind: str
    title: str
    link: str
    read: bool
    created_at: datetime


# ---- network architectures (visual builder)
class ArchitectureIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    framework: Framework = Framework.pytorch
    graph: dict = Field(default_factory=dict)  # {"input": "tabular"|"image", "layers": [...], "positions": {...}}


class ArchitectureOut(ORM):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    framework: Framework
    graph: dict
    created_at: datetime
    updated_at: datetime
