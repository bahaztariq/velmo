"""Sign up, sign in, sign out. Sessions are opaque tokens in an HttpOnly cookie."""

from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, HTTPException, Request, Response, status
from sqlalchemy import delete, func, select

from kerniq_api import audit, secretbox
from kerniq_api.config import get_settings
from kerniq_api.deps import DB, SESSION_COOKIE, CurrentUser
from kerniq_api.models import Session, User, Workspace, WorkspaceMember, WorkspaceRole
from kerniq_api.schemas import LoginIn, RegisterIn, SetupStatus, UserOut
from kerniq_api.security import (
    hash_password,
    hash_token,
    new_session_token,
    verify_password,
    verify_totp,
)

router = APIRouter(prefix="/auth", tags=["auth"])


async def _user_count(db) -> int:
    return await db.scalar(select(func.count()).select_from(User)) or 0


async def _start_session(db, user: User, request: Request, response: Response) -> None:
    token = new_session_token()
    days = get_settings().session_days
    db.add(Session(token_hash=hash_token(token), user_id=user.id,
                   expires_at=datetime.now(UTC) + timedelta(days=days)))
    await db.commit()
    response.set_cookie(
        SESSION_COOKIE, token, max_age=days * 86400, httponly=True, samesite="lax",
        secure=request.url.scheme == "https", path="/",
    )


@router.get("/setup", response_model=SetupStatus)
async def setup_status(db: DB) -> SetupStatus:
    """Whether the first (admin) account still needs to be created."""
    return SetupStatus(needs_setup=await _user_count(db) == 0,
                       allow_signup=get_settings().allow_signup)


@router.post("/register", response_model=UserOut, status_code=201)
async def register(body: RegisterIn, db: DB, request: Request, response: Response) -> User:
    """Create an account and a personal workspace.

    The first account becomes the admin. After that, registration is closed
    unless KERNIQ_ALLOW_SIGNUP is on; admins add users from Settings.
    """
    first = await _user_count(db) == 0
    if not first and not get_settings().allow_signup:
        raise HTTPException(status.HTTP_403_FORBIDDEN,
                            "Sign-up is closed. Ask an admin to create your account.")
    email = body.email.lower()
    if await db.scalar(select(User).where(User.email == email)):
        raise HTTPException(status.HTTP_409_CONFLICT, "An account with this email already exists")
    user = User(email=email, name=body.name.strip(), password_hash=hash_password(body.password),
                is_admin=first)
    db.add(user)
    await db.flush()
    ws = Workspace(name=f"{user.name.split()[0]}'s workspace", created_by=user.id)
    db.add(ws)
    await db.flush()
    db.add(WorkspaceMember(workspace_id=ws.id, user_id=user.id, role=WorkspaceRole.owner))
    await audit.record(db, request, "auth.register", user_id=user.id, actor=user.email, commit=False)
    await db.commit()
    await _start_session(db, user, request, response)
    return user


@router.post("/login", response_model=UserOut)
async def login(body: LoginIn, db: DB, request: Request, response: Response) -> User:
    user = await db.scalar(select(User).where(User.email == body.email.lower()))
    ok = verify_password(body.password, user.password_hash if user else None)
    if not ok or user is None or not user.is_active:
        await audit.record(db, request, "auth.login_failed", user_id=user.id if user else None, actor=body.email.lower(), status=401)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Incorrect email or password")
    if user.totp_enabled:
        if not body.code:
            # The password was right; the app now asks for the code and sends both again.
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "two_factor_required")
        if not _check_second_factor(user, body.code):
            await audit.record(db, request, "auth.two_factor_failed", user_id=user.id, actor=user.email, status=401)
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "That code didn't match. Codes change every 30 seconds.")
    await audit.record(db, request, "auth.login", user_id=user.id, actor=user.email, commit=False)
    await _start_session(db, user, request, response)
    return user


def _check_second_factor(user: User, code: str) -> bool:
    """A current authenticator code, or one unused recovery code (which is then spent)."""
    secret = secretbox.open_(user.totp_secret) if user.totp_secret else None
    if secret and verify_totp(secret, code) is not None:
        return True
    h = hash_token(code.strip().lower())
    if h in (user.recovery_codes or []):
        user.recovery_codes = [c for c in user.recovery_codes if c != h]
        return True
    return False


@router.post("/logout", status_code=204)
async def logout(request: Request, response: Response, db: DB) -> None:
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        sess = await db.scalar(select(Session).where(Session.token_hash == hash_token(token)))
        if sess:
            await audit.record(db, request, "auth.logout", user_id=sess.user_id, actor=sess.user.email, commit=False)
        await db.execute(delete(Session).where(Session.token_hash == hash_token(token)))
        await db.commit()
    response.delete_cookie(SESSION_COOKIE, path="/")


@router.get("/me", response_model=UserOut)
async def me(user: CurrentUser) -> User:
    return user
