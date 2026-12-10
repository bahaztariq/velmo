"""Notes on runs: a short discussion thread per experiment, so a team can talk about results where they are."""

import uuid
from datetime import datetime

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select

from kerniq_api.deps import DB, CurrentUser
from kerniq_api.models import ExperimentNote, Notification, User
from kerniq_api.routers.experiments import get_experiment

router = APIRouter(tags=["notes"])


class NoteIn(BaseModel):
    body: str = Field(min_length=1, max_length=10_000)


class NoteOut(BaseModel):
    id: uuid.UUID
    user_id: uuid.UUID
    author: str
    body: str
    created_at: datetime


@router.get("/experiments/{experiment_id}/notes", response_model=list[NoteOut])
async def list_notes(experiment_id: uuid.UUID, db: DB, user: CurrentUser) -> list[dict]:
    await get_experiment(db, experiment_id, user)
    rows = await db.execute(select(ExperimentNote, User.name).join(User, User.id == ExperimentNote.user_id)
                            .where(ExperimentNote.experiment_id == experiment_id).order_by(ExperimentNote.created_at))
    return [{"id": n.id, "user_id": n.user_id, "author": name, "body": n.body, "created_at": n.created_at} for n, name in rows]


@router.post("/experiments/{experiment_id}/notes", response_model=NoteOut, status_code=201)
async def add_note(experiment_id: uuid.UUID, body: NoteIn, db: DB, user: CurrentUser) -> dict:
    exp = await get_experiment(db, experiment_id, user)
    n = ExperimentNote(experiment_id=exp.id, user_id=user.id, body=body.body)
    db.add(n)
    if exp.created_by != user.id:  # tell whoever ran it
        db.add(Notification(user_id=exp.created_by, kind="note", title=f"{user.name} commented on {exp.name}", link=f"/experiments/{exp.id}"))
    await db.commit()
    await db.refresh(n)
    return {"id": n.id, "user_id": n.user_id, "author": user.name, "body": n.body, "created_at": n.created_at}


@router.delete("/notes/{note_id}", status_code=204)
async def delete_note(note_id: uuid.UUID, db: DB, user: CurrentUser) -> None:
    n = await db.get(ExperimentNote, note_id)
    if n is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Note not found")
    await get_experiment(db, n.experiment_id, user)
    if n.user_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "You can delete your own notes only")
    await db.delete(n)
    await db.commit()
