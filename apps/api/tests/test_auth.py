from conftest import register


async def test_first_user_is_admin_with_personal_workspace(client):
    assert (await client.get("/api/auth/setup")).json()["needs_setup"] is True
    me = await register(client)
    assert me["is_admin"] is True
    ws = (await client.get("/api/workspaces")).json()
    assert [w["name"] for w in ws] == ["Ada's workspace"]
    assert ws[0]["role"] == "owner"
    assert (await client.get("/api/auth/setup")).json()["needs_setup"] is False


async def test_signup_closed_after_first_user(client, user):
    client.cookies.clear()
    res = await client.post("/api/auth/register",
                            json={"email": "eve@example.com", "name": "Eve", "password": "12345678"})
    assert res.status_code == 403


async def test_login_logout_and_session_required(client, user):
    await client.post("/api/auth/logout")
    assert (await client.get("/api/auth/me")).status_code == 401
    bad = await client.post("/api/auth/login",
                            json={"email": "ada@example.com", "password": "wrong-pass"})
    assert bad.status_code == 401
    ok = await client.post("/api/auth/login",
                           json={"email": "ADA@example.com", "password": "correct-horse"})
    assert ok.status_code == 200
    assert (await client.get("/api/auth/me")).json()["email"] == "ada@example.com"


async def test_password_is_hashed(client, user):
    from sqlalchemy import select

    from kerniq_api.db import get_session
    from kerniq_api.main import app
    from kerniq_api.models import User

    gen = app.dependency_overrides[get_session]()
    db = await anext(gen)
    u = await db.scalar(select(User))
    assert u.password_hash.startswith("$argon2")
    await gen.aclose()


async def test_admin_creates_user(client, user):
    res = await client.post("/api/users", json={"email": "bob@example.com", "name": "Bob",
                                                "password": "hunter2hunter2"})
    assert res.status_code == 201
    assert res.json()["is_admin"] is False
