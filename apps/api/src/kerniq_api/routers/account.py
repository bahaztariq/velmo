"""Your own account: password, two-factor sign-in, personal API tokens. Plus password resets and the audit log."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import delete, func, select

from kerniq_api import audit, mailer, secretbox
from kerniq_api.config import get_settings
from kerniq_api.deps import DB, SESSION_COOKIE, CurrentUser
from kerniq_api.models import ApiToken, AuditEvent, PasswordReset, Session, User
from kerniq_api.security import (
    hash_password,
    hash_token,
    new_api_token,
    new_recovery_codes,
    new_session_token,
    new_totp_secret,
    verify_password,
    verify_totp,
)

router = APIRouter(tags=["account"])
RESET_HOURS = 2


def _bad(msg: str, code: int = status.HTTP_422_UNPROCESSABLE_CONTENT):
    raise HTTPException(code, msg)


def _who(user: User, request: Request) -> dict:
    via = (getattr(request.state, "audit_user", None) or (None, None, "session"))[2]
    return {"user_id": user.id, "actor": user.email, "via": via}


def _no_tokens(request: Request) -> None:
    """Account security changes need a signed-in browser session, not a script's token."""
    if (getattr(request.state, "audit_user", None) or (None, None, "session"))[2] == "token":
        _bad("Use the app for this, not an API token", status.HTTP_403_FORBIDDEN)


# ---------------------------------------------------------------- password

class PasswordIn(BaseModel):
    current_password: str
    new_password: str = Field(min_length=8, max_length=200)


@router.post("/auth/password", status_code=204)
async def change_password(body: PasswordIn, db: DB, user: CurrentUser, request: Request) -> None:
    _no_tokens(request)
    if not verify_password(body.current_password, user.password_hash):
        _bad("Your current password is not right", status.HTTP_403_FORBIDDEN)
    user.password_hash = hash_password(body.new_password)
    # Sign out everywhere else; this browser keeps its session.
    keep = hash_token(request.cookies.get(SESSION_COOKIE, ""))
    await db.execute(delete(Session).where(Session.user_id == user.id, Session.token_hash != keep))
    await db.commit()


# ---------------------------------------------------------------- password reset

class ResetRequestIn(BaseModel):
    email: EmailStr


class ResetConfirmIn(BaseModel):
    token: str = Field(min_length=10, max_length=200)
    new_password: str = Field(min_length=8, max_length=200)


async def _new_reset(db, user: User) -> str:
    token = new_session_token()
    await db.execute(delete(PasswordReset).where(PasswordReset.user_id == user.id, PasswordReset.used_at.is_(None)))
    db.add(PasswordReset(user_id=user.id, token_hash=hash_token(token), expires_at=datetime.now(UTC) + timedelta(hours=RESET_HOURS)))
    return token


def _reset_link(request: Request, token: str) -> str:
    base = get_settings().public_url.rstrip("/") or str(request.base_url).rstrip("/")
    return f"{base}/reset-password?token={quote(token)}"


@router.get("/auth/password-reset/available")
async def reset_available() -> dict:
    """Whether "Forgot password" can send email, or people should ask an admin."""
    return {"email": mailer.configured()}


@router.post("/auth/password-reset/request", status_code=202)
async def request_reset(body: ResetRequestIn, db: DB, request: Request) -> dict:
    """Email a reset link. The answer is the same whether or not the account exists."""
    if not mailer.configured():
        _bad("Email isn't set up on this server. Ask an admin for a reset link.", status.HTTP_409_CONFLICT)
    user = await db.scalar(select(User).where(User.email == body.email.lower()))
    if user is not None and user.is_active:
        token = await _new_reset(db, user)
        await audit.record(db, request, "auth.reset_requested", user_id=user.id, actor=user.email, commit=False)
        await db.commit()
        body_text = (f"Someone asked to reset the KERNIQ password for {user.email}.\n\n"
                     f"Open this link within {RESET_HOURS} hours to choose a new one:\n{_reset_link(request, token)}\n\n"
                     "If it wasn't you, ignore this email; your password stays as it is.\n")
        try:
            await run_in_threadpool(mailer.send, user.email, "Reset your KERNIQ password", body_text)
        except Exception as exc:  # noqa: BLE001 - tell the person sending failed, without saying whether the account exists
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"The email server refused the message: {exc}"[:300]) from None
    return {"sent": True}


@router.post("/auth/password-reset/confirm", status_code=204)
async def confirm_reset(body: ResetConfirmIn, db: DB, request: Request) -> None:
    r = await db.scalar(select(PasswordReset).where(PasswordReset.token_hash == hash_token(body.token)))
    exp = r.expires_at.replace(tzinfo=UTC) if r and r.expires_at.tzinfo is None else (r.expires_at if r else None)
    if r is None or r.used_at is not None or exp < datetime.now(UTC):
        _bad("This reset link has expired or was already used. Ask for a new one.", status.HTTP_410_GONE)
    user = await db.get(User, r.user_id)
    user.password_hash = hash_password(body.new_password)
    r.used_at = datetime.now(UTC)
    await db.execute(delete(Session).where(Session.user_id == user.id))  # every old session ends
    await audit.record(db, request, "auth.password_reset", user_id=user.id, actor=user.email, commit=False)
    await db.commit()


@router.post("/users/{user_id}/reset-link")
async def admin_reset_link(user_id: uuid.UUID, db: DB, user: CurrentUser, request: Request) -> dict:
    """For admins: a one-time link to pass to someone who forgot their password."""
    if not user.is_admin:
        _bad("Admins only", status.HTTP_403_FORBIDDEN)
    target = await db.get(User, user_id)
    if target is None:
        _bad("User not found", status.HTTP_404_NOT_FOUND)
    token = await _new_reset(db, target)
    await db.commit()
    return {"link": _reset_link(request, token), "expires_hours": RESET_HOURS}


# ---------------------------------------------------------------- two-factor sign-in

class CodeIn(BaseModel):
    code: str = Field(min_length=6, max_length=32)


class DisableIn(BaseModel):
    password: str


@router.post("/auth/2fa/setup")
async def setup_2fa(db: DB, user: CurrentUser, request: Request) -> dict:
    """Start setting up an authenticator app. Nothing changes at sign-in until a code is confirmed."""
    _no_tokens(request)
    if user.totp_enabled:
        _bad("Two-factor sign-in is already on", status.HTTP_409_CONFLICT)
    secret = new_totp_secret()
    user.totp_secret = secretbox.seal(secret)
    await db.commit()
    uri = f"otpauth://totp/KERNIQ:{quote(user.email)}?secret={secret}&issuer=KERNIQ&digits=6&period=30"
    return {"secret": secret, "uri": uri}


@router.post("/auth/2fa/enable")
async def enable_2fa(body: CodeIn, db: DB, user: CurrentUser, request: Request) -> dict:
    _no_tokens(request)
    if user.totp_enabled:
        _bad("Two-factor sign-in is already on", status.HTTP_409_CONFLICT)
    if not user.totp_secret or verify_totp(secretbox.open_(user.totp_secret), body.code) is None:
        _bad("That code didn't match. Check the time on your phone and try the newest code.")
    codes = new_recovery_codes()
    user.totp_enabled, user.recovery_codes = True, [hash_token(c) for c in codes]
    await db.commit()
    return {"recovery_codes": codes}


@router.post("/auth/2fa/disable", status_code=204)
async def disable_2fa(body: DisableIn, db: DB, user: CurrentUser, request: Request) -> None:
    _no_tokens(request)
    if not verify_password(body.password, user.password_hash):
        _bad("Your password is not right", status.HTTP_403_FORBIDDEN)
    user.totp_enabled, user.totp_secret, user.recovery_codes = False, None, []
    await db.commit()


@router.post("/users/{user_id}/2fa/reset", status_code=204)
async def admin_reset_2fa(user_id: uuid.UUID, db: DB, user: CurrentUser) -> None:
    """For admins: turn off two-factor for someone who lost their phone and recovery codes."""
    if not user.is_admin:
        _bad("Admins only", status.HTTP_403_FORBIDDEN)
    target = await db.get(User, user_id)
    if target is None:
        _bad("User not found", status.HTTP_404_NOT_FOUND)
    target.totp_enabled, target.totp_secret, target.recovery_codes = False, None, []
    await db.commit()


# ---------------------------------------------------------------- personal API tokens

class TokenIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    expires_days: int | None = Field(default=90, ge=1, le=3650)


class TokenOut(BaseModel):
    id: uuid.UUID
    name: str
    prefix: str
    created_at: datetime
    expires_at: datetime | None
    last_used_at: datetime | None


@router.get("/auth/tokens", response_model=list[TokenOut])
async def list_tokens(db: DB, user: CurrentUser) -> list[ApiToken]:
    return list(await db.scalars(select(ApiToken).where(ApiToken.user_id == user.id).order_by(ApiToken.created_at.desc())))


@router.post("/auth/tokens", status_code=201)
async def create_token(body: TokenIn, db: DB, user: CurrentUser, request: Request) -> dict:
    _no_tokens(request)
    if (await db.scalar(select(func.count()).select_from(ApiToken).where(ApiToken.user_id == user.id)) or 0) >= 50:
        _bad("You have 50 tokens; delete some first", status.HTTP_409_CONFLICT)
    raw = new_api_token()
    tok = ApiToken(user_id=user.id, name=body.name.strip(), token_hash=hash_token(raw), prefix=raw[:10],
                   expires_at=datetime.now(UTC) + timedelta(days=body.expires_days) if body.expires_days else None)
    db.add(tok)
    await db.commit()
    return {**TokenOut.model_validate(tok, from_attributes=True).model_dump(mode="json"), "token": raw}


@router.delete("/auth/tokens/{token_id}", status_code=204)
async def delete_token(token_id: uuid.UUID, db: DB, user: CurrentUser) -> None:
    tok = await db.get(ApiToken, token_id)
    if tok is None or tok.user_id != user.id:
        _bad("Token not found", status.HTTP_404_NOT_FOUND)
    await db.delete(tok)
    await db.commit()


# ---------------------------------------------------------------- audit log

class AuditOut(BaseModel):
    id: uuid.UUID
    created_at: datetime
    actor: str
    action: str
    method: str
    path: str
    status: int
    ip: str
    via: str
    detail: dict


@router.get("/audit", response_model=list[AuditOut])
async def list_audit(db: DB, user: CurrentUser, limit: int = Query(100, ge=1, le=500), before: datetime | None = None,
                     actor: str | None = Query(None, max_length=320), action: str | None = Query(None, max_length=80)) -> list[AuditEvent]:
    """For admins: newest first. Page with before=<created_at of the last row>."""
    if not user.is_admin:
        _bad("Admins only", status.HTTP_403_FORBIDDEN)
    q = select(AuditEvent).order_by(AuditEvent.created_at.desc()).limit(limit)
    if before:
        q = q.where(AuditEvent.created_at < before)
    if actor:
        q = q.where(AuditEvent.actor.ilike(f"%{actor}%"))
    if action:
        q = q.where(AuditEvent.action.ilike(f"%{action}%"))
    return list(await db.scalars(q))
