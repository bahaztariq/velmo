"""Shared request dependencies: current user and workspace/project access checks."""

import uuid
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import Cookie, Depends, Header, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.requests import HTTPConnection

from velmo_api.db import get_session
from velmo_api.models import (
    ApiToken,
    Project,
    Session,
    User,
    Workspace,
    WorkspaceMember,
    WorkspaceRole,
)
from velmo_api.security import hash_token

SESSION_COOKIE = "velmo_session"
LEGACY_SESSION_COOKIE = "kerniq_session"  # from before the rename; still read so nobody is signed out by an update

DB = Annotated[AsyncSession, Depends(get_session)]


def session_token(conn: HTTPConnection) -> str | None:
    return conn.cookies.get(SESSION_COOKIE) or conn.cookies.get(LEGACY_SESSION_COOKIE)


def _aware(t: datetime | None) -> datetime | None:
    return t.replace(tzinfo=UTC) if t is not None and t.tzinfo is None else t  # SQLite drops tz info


async def current_user(
    request: HTTPConnection, db: DB, token: Annotated[str | None, Cookie(alias=SESSION_COOKIE)] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> User:
    """The signed-in user, from the session cookie or a personal API token (Authorization: Bearer vl_...)."""
    if authorization and authorization.lower().startswith("bearer "):
        raw = authorization[7:].strip()
        tok = await db.scalar(select(ApiToken).where(ApiToken.token_hash == hash_token(raw)))
        if tok is None or not tok.user.is_active or (tok.expires_at is not None and _aware(tok.expires_at) < datetime.now(UTC)):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired API token")
        now_ = datetime.now(UTC)
        if tok.last_used_at is None or now_ - _aware(tok.last_used_at) > timedelta(minutes=1):
            tok.last_used_at = now_
            await db.commit()
        request.state.audit_user = (tok.user.id, tok.user.email, "token")
        return tok.user
    token = token or session_token(request)
    if not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not signed in")
    sess = await db.scalar(select(Session).where(Session.token_hash == hash_token(token)))
    expires = _aware(sess.expires_at) if sess else None
    if sess is None or expires < datetime.now(UTC) or not sess.user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Session expired")
    request.state.audit_user = (sess.user.id, sess.user.email, "session")
    return sess.user


CurrentUser = Annotated[User, Depends(current_user)]

ROLE_RANK = {WorkspaceRole.viewer: -1, WorkspaceRole.member: 0, WorkspaceRole.admin: 1, WorkspaceRole.owner: 2}

# Set per request by middleware in main.py: viewers may read (GET) anything a member can, and change nothing.
request_method: ContextVar[str] = ContextVar("request_method", default="GET")


async def workspace_role(db: AsyncSession, workspace_id: uuid.UUID, user: User) -> WorkspaceRole:
    """Return the user's role, or 404 (not 403) so workspace ids don't leak."""
    member = await db.scalar(select(WorkspaceMember).where(
        WorkspaceMember.workspace_id == workspace_id, WorkspaceMember.user_id == user.id))
    if member is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Workspace not found")
    return member.role


async def require_workspace(db: AsyncSession, workspace_id: uuid.UUID, user: User,
                            min_role: WorkspaceRole = WorkspaceRole.member) -> Workspace:
    role = await workspace_role(db, workspace_id, user)
    if role == WorkspaceRole.viewer and min_role == WorkspaceRole.member and request_method.get() in ("GET", "HEAD"):
        role = WorkspaceRole.member  # read access
    if role == WorkspaceRole.viewer:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Viewers can look but not change anything. Ask an admin for the member role.")
    if ROLE_RANK[role] < ROLE_RANK[min_role]:
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"Requires {min_role.value} role")
    ws = await db.get(Workspace, workspace_id)
    assert ws is not None
    return ws


async def require_project(db: AsyncSession, project_id: uuid.UUID, user: User,
                          min_role: WorkspaceRole = WorkspaceRole.member) -> Project:
    project = await db.get(Project, project_id)
    if project is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Project not found")
    try:
        await require_workspace(db, project.workspace_id, user, min_role)
    except HTTPException as exc:
        if exc.status_code == 404:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Project not found") from None
        raise
    return project
