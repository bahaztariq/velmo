"""Request and response models."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from kerniq_api.models import (
    DatasetFormat,
    ProjectCategory,
    ProjectStatus,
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


class UserOut(ORM):
    id: uuid.UUID
    email: str
    name: str
    is_admin: bool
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
