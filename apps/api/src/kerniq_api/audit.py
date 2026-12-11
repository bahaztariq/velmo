"""The audit log: every successful change made through the API, plus sign-in events.

The middleware writes one row per POST, PUT, PATCH or DELETE that succeeded (status below 400).
Reads are not logged. Request bodies are never stored, so passwords and keys can't end up here.
"""

from __future__ import annotations

import logging
import uuid

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from kerniq_api.models import AuditEvent

log = logging.getLogger("kerniq.audit")
CHANGES = {"POST", "PUT", "PATCH", "DELETE"}
# Paths that are not someone changing something: serving predictions and the live channel.
SKIP = ("/api/serve/", "/api/live", "/api/health")


def client_ip(request: Request) -> str:
    # The bundled nginx appends the address it saw; earlier entries come from the client and could be made up.
    fwd = request.headers.get("x-forwarded-for", "")
    return (fwd.split(",")[-1].strip() if fwd else (request.client.host if request.client else ""))[:64]


async def record(db: AsyncSession, request: Request | None, action: str, *, user_id: uuid.UUID | None = None, actor: str = "",
                 status: int = 200, via: str = "session", detail: dict | None = None, commit: bool = True) -> None:
    db.add(AuditEvent(user_id=user_id, actor=actor[:320], action=action[:80], status=status, via=via, detail=detail or {},
                      method=request.method if request else "", path=str(request.url.path)[:500] if request else "",
                      ip=client_ip(request) if request else ""))
    if commit:
        await db.commit()


def _action(request: Request) -> str:
    route = request.scope.get("route")
    template = getattr(route, "path", None) or request.url.path
    return f"{request.method} {template.removeprefix('/api')}"


async def middleware(request: Request, call_next):
    response = await call_next(request)
    if request.method not in CHANGES or response.status_code >= 400 or request.url.path.startswith(SKIP):
        return response
    who = getattr(request.state, "audit_user", None)
    if who is None:  # sign-in and sign-up log themselves with more detail
        return response
    from kerniq_api.db import get_session

    maker = request.app.dependency_overrides.get(get_session, get_session)
    try:
        gen = maker()
        db = await gen.__anext__()
        try:
            await record(db, request, _action(request), user_id=who[0], actor=who[1], status=response.status_code, via=who[2],
                         detail={k: v for k, v in request.path_params.items()} if request.path_params else None)
        finally:
            await gen.aclose()
    except Exception:
        log.warning("Could not write the audit event for %s %s", request.method, request.url.path, exc_info=True)
    return response
