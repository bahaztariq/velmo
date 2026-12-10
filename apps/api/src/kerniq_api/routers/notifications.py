"""In-app notifications (run finished, run failed, ...)."""

import uuid

from fastapi import APIRouter
from sqlalchemy import select, update

from kerniq_api.deps import DB, CurrentUser
from kerniq_api.models import Notification
from kerniq_api.schemas import NotificationOut

router = APIRouter(prefix="/notifications", tags=["notifications"])


@router.get("", response_model=list[NotificationOut])
async def list_notifications(db: DB, user: CurrentUser, unread: bool = False) -> list[Notification]:
    q = select(Notification).where(Notification.user_id == user.id)
    if unread:
        q = q.where(Notification.read.is_(False))
    return list(await db.scalars(q.order_by(Notification.created_at.desc()).limit(50)))


@router.post("/{notification_id}/read", status_code=204)
async def mark_read(notification_id: uuid.UUID, db: DB, user: CurrentUser) -> None:
    await db.execute(update(Notification).where(Notification.id == notification_id, Notification.user_id == user.id)
                     .values(read=True))
    await db.commit()


@router.post("/read-all", status_code=204)
async def mark_all_read(db: DB, user: CurrentUser) -> None:
    await db.execute(update(Notification).where(Notification.user_id == user.id).values(read=True))
    await db.commit()
