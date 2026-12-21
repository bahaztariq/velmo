import uuid

from starlette.websockets import WebSocket

from kerniq_api.deps import SESSION_COOKIE
from kerniq_api.routers import live


async def test_project_socket_requires_valid_session(client, project, db_session, monkeypatch):
    from sqlalchemy.ext.asyncio import async_sessionmaker

    monkeypatch.setattr(live, "SessionLocal", async_sessionmaker(db_session.bind, expire_on_commit=False))
    project_id = uuid.UUID(project["id"])

    def socket(token):
        headers = [(b"cookie", f"{SESSION_COOKIE}={token}".encode())]
        return WebSocket({"type": "websocket", "headers": headers}, None, None)

    ws = socket(client.cookies[SESSION_COOKIE])
    assert await live._authorise(ws, project_id, None) == project_id
    assert await live._authorise(socket("invalid"), project_id, None) is None
    assert await live._authorise(ws, uuid.uuid4(), None) is None
