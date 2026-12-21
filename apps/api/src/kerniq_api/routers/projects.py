"""Projects live inside a workspace."""

import shutil
import uuid

from fastapi import APIRouter
from sqlalchemy import func, select

from kerniq_api import storage
from kerniq_api.deps import DB, CurrentUser, require_project, require_workspace
from kerniq_api.models import (
    Dataset,
    DatasetVersion,
    Project,
    ProjectStatus,
    WorkspaceRole,
)
from kerniq_api.schemas import ProjectIn, ProjectOut, ProjectPatch

router = APIRouter(tags=["projects"])


async def _out(db, projects: list[Project]) -> list[ProjectOut]:
    ids = [p.id for p in projects]
    counts = dict((await db.execute(
        select(Dataset.project_id, func.count()).where(Dataset.project_id.in_(ids))
        .group_by(Dataset.project_id))).all()) if ids else {}
    return [ProjectOut.model_validate(p).model_copy(update={"dataset_count": counts.get(p.id, 0)})
            for p in projects]


@router.get("/workspaces/{workspace_id}/projects", response_model=list[ProjectOut])
async def list_projects(workspace_id: uuid.UUID, db: DB, user: CurrentUser,
                        include_archived: bool = False) -> list[ProjectOut]:
    await require_workspace(db, workspace_id, user)
    q = select(Project).where(Project.workspace_id == workspace_id)
    if not include_archived:
        q = q.where(Project.status == ProjectStatus.active)
    return await _out(db, list(await db.scalars(q.order_by(Project.updated_at.desc()))))


@router.post("/workspaces/{workspace_id}/projects", response_model=ProjectOut, status_code=201)
async def create_project(workspace_id: uuid.UUID, body: ProjectIn, db: DB,
                         user: CurrentUser) -> ProjectOut:
    await require_workspace(db, workspace_id, user)
    p = Project(workspace_id=workspace_id, name=body.name.strip(), description=body.description,
                category=body.category, created_by=user.id,
                settings={"workflow": body.workflow} if body.workflow else {})
    db.add(p)
    await db.commit()
    return (await _out(db, [p]))[0]


@router.get("/projects/{project_id}", response_model=ProjectOut)
async def get_project(project_id: uuid.UUID, db: DB, user: CurrentUser) -> ProjectOut:
    return (await _out(db, [await require_project(db, project_id, user)]))[0]


@router.patch("/projects/{project_id}", response_model=ProjectOut)
async def update_project(project_id: uuid.UUID, body: ProjectPatch, db: DB,
                         user: CurrentUser) -> ProjectOut:
    p = await require_project(db, project_id, user)
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(p, k, v)
    await db.commit()
    return (await _out(db, [p]))[0]


@router.post("/projects/{project_id}/archive", response_model=ProjectOut)
async def archive_project(project_id: uuid.UUID, db: DB, user: CurrentUser) -> ProjectOut:
    p = await require_project(db, project_id, user)
    p.status = ProjectStatus.archived
    await db.commit()
    return (await _out(db, [p]))[0]


@router.post("/projects/{project_id}/unarchive", response_model=ProjectOut)
async def unarchive_project(project_id: uuid.UUID, db: DB, user: CurrentUser) -> ProjectOut:
    p = await require_project(db, project_id, user)
    p.status = ProjectStatus.active
    await db.commit()
    return (await _out(db, [p]))[0]


@router.post("/projects/{project_id}/duplicate", response_model=ProjectOut, status_code=201)
async def duplicate_project(project_id: uuid.UUID, db: DB, user: CurrentUser) -> ProjectOut:
    """Copy the project's settings and datasets (latest version of each) into a new project."""
    src = await require_project(db, project_id, user)
    dup = Project(workspace_id=src.workspace_id, name=f"{src.name} (copy)",
                  description=src.description, category=src.category,
                  settings=dict(src.settings or {}), created_by=user.id)
    db.add(dup)
    await db.flush()
    for ds in await db.scalars(select(Dataset).where(Dataset.project_id == src.id)):
        if not ds.versions:
            continue
        latest = ds.versions[-1]
        new_ds = Dataset(project_id=dup.id, name=ds.name, description=ds.description,
                         format=ds.format, created_by=user.id)
        db.add(new_ds)
        await db.flush()
        dest = storage.version_path(dup.id, new_ds.id, 1, latest.original_filename)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(latest.storage_path, dest)
        db.add(DatasetVersion(dataset_id=new_ds.id, version=1,
                              original_filename=latest.original_filename,
                              storage_path=str(dest), size_bytes=latest.size_bytes,
                              sha256=latest.sha256, row_count=latest.row_count,
                              profile=latest.profile, created_by=user.id))
    await db.commit()
    return (await _out(db, [dup]))[0]


@router.delete("/projects/{project_id}", status_code=204)
async def delete_project(project_id: uuid.UUID, db: DB, user: CurrentUser) -> None:
    p = await require_project(db, project_id, user, WorkspaceRole.admin)
    await db.delete(p)
    await db.commit()
    storage.remove_project(p.id)
