import os

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from kerniq_api import models  # noqa: F401
from kerniq_api.config import get_settings
from kerniq_api.db import Base, get_session
from kerniq_api.main import app

# Tests run against SQLite by default; set KERNIQ_TEST_DATABASE_URL to use Postgres.
TEST_DB = os.environ.get("KERNIQ_TEST_DATABASE_URL", "sqlite+aiosqlite://")


@pytest.fixture
async def client(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "data_dir", tmp_path)
    monkeypatch.setattr(get_settings(), "allow_signup", False)
    engine = create_async_engine(TEST_DB)
    if TEST_DB.startswith("sqlite"):
        @event.listens_for(engine.sync_engine, "connect")
        def _fk(conn, _):
            conn.execute("PRAGMA foreign_keys=ON")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    maker = async_sessionmaker(engine, expire_on_commit=False)

    async def override():
        async with maker() as s:
            yield s

    app.dependency_overrides[get_session] = override
    from kerniq_api import imports
    monkeypatch.setattr(imports, "session_maker", lambda: maker)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    await engine.dispose()


async def register(client, email="ada@example.com", name="Ada Lovelace", password="correct-horse"):
    res = await client.post("/api/auth/register",
                            json={"email": email, "name": name, "password": password})
    assert res.status_code == 201, res.text
    return res.json()


@pytest.fixture
async def user(client):
    return await register(client)


@pytest.fixture
async def workspace(client, user):
    return (await client.get("/api/workspaces")).json()[0]


@pytest.fixture
async def project(client, workspace):
    res = await client.post(f"/api/workspaces/{workspace['id']}/projects",
                            json={"name": "Churn", "category": "classic_ml"})
    assert res.status_code == 201, res.text
    return res.json()


@pytest.fixture
async def db_session(client):
    """A session on the same test database the API uses, for setting up states the API can't reach directly."""
    gen = app.dependency_overrides[get_session]()
    s = await gen.__anext__()
    yield s
    await gen.aclose()
