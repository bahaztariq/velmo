"""Workspaces group projects and members. Every user gets a personal one at sign-up."""

import uuid

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import func, select

from kerniq_api.deps import DB, CurrentUser, require_workspace
from kerniq_api.models import (
    Dataset,
    DatasetVersion,
    Project,
    ProjectStatus,
    User,
    Workspace,
    WorkspaceMember,
    WorkspaceRole,
)
from kerniq_api.schemas import (
    MemberIn,
    MemberOut,
    WorkspaceIn,
    WorkspaceOut,
    WorkspaceOverview,
    WorkspacePatch,
)

router = APIRouter(prefix="/workspaces", tags=["workspaces"])


@router.get("", response_model=list[WorkspaceOut])
async def list_workspaces(db: DB, user: CurrentUser) -> list[WorkspaceOut]:
    rows = await db.execute(
        select(Workspace, WorkspaceMember.role)
        .join(WorkspaceMember, WorkspaceMember.workspace_id == Workspace.id)
        .where(WorkspaceMember.user_id == user.id)
        .order_by(Workspace.created_at))
    return [WorkspaceOut.model_validate(ws).model_copy(update={"role": role}) for ws, role in rows]


@router.post("", response_model=WorkspaceOut, status_code=201)
async def create_workspace(body: WorkspaceIn, db: DB, user: CurrentUser) -> WorkspaceOut:
    ws = Workspace(name=body.name.strip(), description=body.description, created_by=user.id)
    db.add(ws)
    await db.flush()
    db.add(WorkspaceMember(workspace_id=ws.id, user_id=user.id, role=WorkspaceRole.owner))
    await db.commit()
    return WorkspaceOut.model_validate(ws).model_copy(update={"role": WorkspaceRole.owner})


@router.get("/{workspace_id}", response_model=WorkspaceOut)
async def get_workspace(workspace_id: uuid.UUID, db: DB, user: CurrentUser) -> Workspace:
    return await require_workspace(db, workspace_id, user)


@router.patch("/{workspace_id}", response_model=WorkspaceOut)
async def update_workspace(workspace_id: uuid.UUID, body: WorkspacePatch, db: DB,
                           user: CurrentUser) -> Workspace:
    ws = await require_workspace(db, workspace_id, user, WorkspaceRole.admin)
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(ws, k, v)
    await db.commit()
    return ws


@router.delete("/{workspace_id}", status_code=204)
async def delete_workspace(workspace_id: uuid.UUID, db: DB, user: CurrentUser) -> None:
    ws = await require_workspace(db, workspace_id, user, WorkspaceRole.owner)
    if await db.scalar(select(func.count()).select_from(Project)
                       .where(Project.workspace_id == ws.id)):
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "Delete or move this workspace's projects first")
    await db.delete(ws)
    await db.commit()


@router.get("/{workspace_id}/overview", response_model=WorkspaceOverview)
async def overview(workspace_id: uuid.UUID, db: DB, user: CurrentUser) -> WorkspaceOverview:
    await require_workspace(db, workspace_id, user)
    by_status = dict((await db.execute(
        select(Project.status, func.count()).where(Project.workspace_id == workspace_id)
        .group_by(Project.status))).all())
    ds_count, ds_bytes = (await db.execute(
        select(func.count(func.distinct(Dataset.id)), func.coalesce(func.sum(DatasetVersion.size_bytes), 0))
        .select_from(Dataset).join(Project, Project.id == Dataset.project_id)
        .outerjoin(DatasetVersion, DatasetVersion.dataset_id == Dataset.id)
        .where(Project.workspace_id == workspace_id))).one()
    members = await db.scalar(select(func.count()).select_from(WorkspaceMember)
                              .where(WorkspaceMember.workspace_id == workspace_id))
    active = by_status.get(ProjectStatus.active, 0)
    archived = by_status.get(ProjectStatus.archived, 0)
    return WorkspaceOverview(projects=active + archived, active_projects=active,
                             archived_projects=archived, datasets=ds_count,
                             dataset_bytes=int(ds_bytes), members=members or 0)


# ---- members

@router.get("/{workspace_id}/members", response_model=list[MemberOut])
async def list_members(workspace_id: uuid.UUID, db: DB, user: CurrentUser) -> list[WorkspaceMember]:
    await require_workspace(db, workspace_id, user)
    return list(await db.scalars(select(WorkspaceMember)
                                 .where(WorkspaceMember.workspace_id == workspace_id)
                                 .order_by(WorkspaceMember.created_at)))


@router.post("/{workspace_id}/members", response_model=MemberOut, status_code=201)
async def add_member(workspace_id: uuid.UUID, body: MemberIn, db: DB,
                     user: CurrentUser) -> WorkspaceMember:
    await require_workspace(db, workspace_id, user, WorkspaceRole.admin)
    if body.role == WorkspaceRole.owner:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "A workspace has a single owner")
    target = await db.scalar(select(User).where(User.email == body.email.lower()))
    if target is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No user with that email on this server")
    exists = await db.scalar(select(WorkspaceMember).where(
        WorkspaceMember.workspace_id == workspace_id, WorkspaceMember.user_id == target.id))
    if exists:
        raise HTTPException(status.HTTP_409_CONFLICT, "Already a member")
    m = WorkspaceMember(workspace_id=workspace_id, user_id=target.id, role=body.role)
    db.add(m)
    await db.commit()
    await db.refresh(m, ["user"])
    return m


@router.delete("/{workspace_id}/members/{user_id}", status_code=204)
async def remove_member(workspace_id: uuid.UUID, user_id: uuid.UUID, db: DB,
                        user: CurrentUser) -> None:
    if user_id != user.id:  # anyone may leave; removing others needs admin
        await require_workspace(db, workspace_id, user, WorkspaceRole.admin)
    m = await db.scalar(select(WorkspaceMember).where(
        WorkspaceMember.workspace_id == workspace_id, WorkspaceMember.user_id == user_id))
    if m is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not a member")
    if m.role == WorkspaceRole.owner:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The owner can't be removed")
    await db.delete(m)
    await db.commit()


class RoleIn(BaseModel):
    role: WorkspaceRole


@router.patch("/{workspace_id}/members/{user_id}", response_model=MemberOut)
async def change_role(workspace_id: uuid.UUID, user_id: uuid.UUID, body: RoleIn, db: DB, user: CurrentUser) -> WorkspaceMember:
    await require_workspace(db, workspace_id, user, WorkspaceRole.admin)
    if body.role == WorkspaceRole.owner:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "A workspace has a single owner")
    m = await db.scalar(select(WorkspaceMember).where(WorkspaceMember.workspace_id == workspace_id, WorkspaceMember.user_id == user_id))
    if m is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not a member")
    if m.role == WorkspaceRole.owner:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The owner's role can't be changed")
    m.role = body.role
    await db.commit()
    await db.refresh(m, ["user"])
    return m
