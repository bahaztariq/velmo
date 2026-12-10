"""Admin user management (registration is closed after the first account by default)."""

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from kerniq_api.deps import DB, CurrentUser
from kerniq_api.models import User, Workspace, WorkspaceMember, WorkspaceRole
from kerniq_api.schemas import RegisterIn, UserOut
from kerniq_api.security import hash_password

router = APIRouter(prefix="/users", tags=["users"])


def _require_admin(user: User) -> None:
    if not user.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admins only")


@router.get("", response_model=list[UserOut])
async def list_users(db: DB, user: CurrentUser) -> list[User]:
    _require_admin(user)
    return list(await db.scalars(select(User).order_by(User.created_at)))


@router.post("", response_model=UserOut, status_code=201)
async def create_user(body: RegisterIn, db: DB, user: CurrentUser) -> User:
    _require_admin(user)
    email = body.email.lower()
    if await db.scalar(select(User).where(User.email == email)):
        raise HTTPException(status.HTTP_409_CONFLICT, "An account with this email already exists")
    new = User(email=email, name=body.name.strip(), password_hash=hash_password(body.password))
    db.add(new)
    await db.flush()
    ws = Workspace(name=f"{new.name.split()[0]}'s workspace", created_by=new.id)
    db.add(ws)
    await db.flush()
    db.add(WorkspaceMember(workspace_id=ws.id, user_id=new.id, role=WorkspaceRole.owner))
    await db.commit()
    return new
