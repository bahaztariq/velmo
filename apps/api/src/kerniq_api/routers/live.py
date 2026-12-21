"""WebSockets that forward worker events (status, progress, metrics) to the dashboard."""

import asyncio
import uuid

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from kerniq_api import events
from kerniq_api.config import get_settings
from kerniq_api.db import SessionLocal
from kerniq_api.deps import SESSION_COOKIE, current_user, require_project
from kerniq_api.models import Experiment

router = APIRouter(tags=["live"])


async def _authorise(ws: WebSocket, project_id: uuid.UUID | None, experiment_id: uuid.UUID | None) -> uuid.UUID | None:
    async with SessionLocal() as db:
        try:
            user = await current_user(ws, db, token=ws.cookies.get(SESSION_COOKIE))
            if experiment_id:
                exp = await db.get(Experiment, experiment_id)
                if exp is None:
                    return None
                project_id = exp.project_id
            await require_project(db, project_id, user)
            return project_id
        except Exception:  # noqa: BLE001 - any auth failure closes the socket
            return None


async def _forward(ws: WebSocket, channel: str) -> None:
    from redis.asyncio import Redis

    r = Redis.from_url(get_settings().redis_url)
    pubsub = r.pubsub()
    await pubsub.subscribe(channel)

    async def pump():
        async for msg in pubsub.listen():
            if msg["type"] == "message":
                await ws.send_text(msg["data"].decode())

    async def watch_close():
        while True:
            await ws.receive_text()  # raises on disconnect; client pings are ignored

    tasks = [asyncio.create_task(pump()), asyncio.create_task(watch_close())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for t in tasks:
            t.cancel()
        await pubsub.unsubscribe(channel)
        await pubsub.aclose()
        await r.aclose()


@router.websocket("/ws/experiments/{experiment_id}")
async def experiment_events(ws: WebSocket, experiment_id: uuid.UUID) -> None:
    if await _authorise(ws, None, experiment_id) is None:
        await ws.close(code=4404)
        return
    await ws.accept()
    try:
        await _forward(ws, events.experiment_channel(experiment_id))
    except WebSocketDisconnect:
        pass


@router.websocket("/ws/projects/{project_id}")
async def project_events(ws: WebSocket, project_id: uuid.UUID) -> None:
    if await _authorise(ws, project_id, None) is None:
        await ws.close(code=4404)
        return
    await ws.accept()
    try:
        await _forward(ws, events.project_channel(project_id))
    except WebSocketDisconnect:
        pass
