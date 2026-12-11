"""API tokens, password change and reset, two-factor sign-in and the audit log."""

import time

from conftest import register
from httpx import ASGITransport, AsyncClient

from kerniq_api import mailer
from kerniq_api.main import app
from kerniq_api.security import totp_code, totp_step


async def _fresh():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def test_api_token_acts_as_its_user_and_can_be_revoked(client, user, workspace):
    r = await client.post("/api/auth/tokens", json={"name": "notebook", "expires_days": 30})
    assert r.status_code == 201, r.text
    raw, tid = r.json()["token"], r.json()["id"]
    assert raw.startswith("kq_") and r.json()["prefix"] == raw[:10]
    listed = (await client.get("/api/auth/tokens")).json()
    assert [t["name"] for t in listed] == ["notebook"] and "token" not in listed[0]

    async with await _fresh() as bot:
        h = {"Authorization": f"Bearer {raw}"}
        assert (await bot.get("/api/auth/me", headers=h)).json()["email"] == user["email"]
        assert (await bot.get("/api/workspaces", headers=h)).json()[0]["id"] == workspace["id"]
        # A token can't mint more tokens or change account security.
        assert (await bot.post("/api/auth/tokens", json={"name": "x"}, headers=h)).status_code == 403
        assert (await bot.get("/api/auth/me", headers={"Authorization": "Bearer kq_wrong"})).status_code == 401
        assert (await client.delete(f"/api/auth/tokens/{tid}")).status_code == 204
        assert (await bot.get("/api/auth/me", headers=h)).status_code == 401


async def test_change_password_needs_the_current_one(client, user):
    bad = await client.post("/api/auth/password", json={"current_password": "nope-nope", "new_password": "a-new-password"})
    assert bad.status_code == 403
    ok = await client.post("/api/auth/password", json={"current_password": "correct-horse", "new_password": "a-new-password"})
    assert ok.status_code == 204
    assert (await client.get("/api/auth/me")).status_code == 200  # this browser stays signed in
    async with await _fresh() as other:
        assert (await other.post("/api/auth/login", json={"email": user["email"], "password": "a-new-password"})).status_code == 200


async def test_admin_reset_link_sets_a_new_password_once(client, user):
    await client.post("/api/users", json={"email": "bob@example.com", "name": "Bob", "password": "bob-password"})
    bob = next(u for u in (await client.get("/api/users")).json() if u["email"] == "bob@example.com")
    link = (await client.post(f"/api/users/{bob['id']}/reset-link")).json()["link"]
    token = link.split("token=")[1]
    async with await _fresh() as anon:
        assert (await anon.post("/api/auth/password-reset/confirm", json={"token": token, "new_password": "bobs-new-one"})).status_code == 204
        again = await anon.post("/api/auth/password-reset/confirm", json={"token": token, "new_password": "another-one"})
        assert again.status_code == 410
        assert (await anon.post("/api/auth/login", json={"email": "bob@example.com", "password": "bobs-new-one"})).status_code == 200
        # Non-admins can't make links.
        assert (await anon.post(f"/api/users/{user['id']}/reset-link")).status_code == 403


async def test_reset_by_email_does_not_reveal_accounts(client, user, monkeypatch):
    async with await _fresh() as anon:
        assert (await anon.post("/api/auth/password-reset/request", json={"email": user["email"]})).status_code == 409  # no SMTP
        monkeypatch.setattr(mailer, "configured", lambda: True)
        sent = []
        monkeypatch.setattr(mailer, "send", lambda to, subject, body: sent.append((to, body)))
        a = await anon.post("/api/auth/password-reset/request", json={"email": user["email"]})
        b = await anon.post("/api/auth/password-reset/request", json={"email": "ghost@example.com"})
        assert a.status_code == b.status_code == 202 and a.json() == b.json()
        assert len(sent) == 1 and sent[0][0] == user["email"] and "/reset-password?token=" in sent[0][1]


async def test_two_factor_sign_in(client, user):
    setup = (await client.post("/api/auth/2fa/setup")).json()
    secret = setup["secret"]
    assert setup["uri"].startswith("otpauth://totp/KERNIQ:")
    assert (await client.post("/api/auth/2fa/enable", json={"code": "000000"})).status_code == 422
    codes = (await client.post("/api/auth/2fa/enable", json={"code": totp_code(secret, totp_step())})).json()["recovery_codes"]
    assert len(codes) == 8 and (await client.get("/api/auth/me")).json()["totp_enabled"]

    creds = {"email": user["email"], "password": "correct-horse"}
    async with await _fresh() as c2:
        need = await c2.post("/api/auth/login", json=creds)
        assert need.status_code == 401 and need.json()["detail"] == "two_factor_required"
        assert (await c2.post("/api/auth/login", json={**creds, "code": "123456"})).status_code == 401
        assert (await c2.post("/api/auth/login", json={**creds, "code": totp_code(secret, totp_step(time.time() - 30))})).status_code == 200
    async with await _fresh() as c3:  # a recovery code works once
        assert (await c3.post("/api/auth/login", json={**creds, "code": codes[0]})).status_code == 200
        assert (await c3.post("/api/auth/login", json={**creds, "code": codes[0]})).status_code == 401
    assert (await client.post("/api/auth/2fa/disable", json={"password": "wrong"})).status_code == 403
    assert (await client.post("/api/auth/2fa/disable", json={"password": "correct-horse"})).status_code == 204
    async with await _fresh() as c4:
        assert (await c4.post("/api/auth/login", json=creds)).status_code == 200


async def test_audit_log_records_changes_and_sign_ins(client, user, workspace):
    await client.post(f"/api/workspaces/{workspace['id']}/projects", json={"name": "Audit me", "category": "classic_ml"})
    async with await _fresh() as anon:
        await anon.post("/api/auth/login", json={"email": user["email"], "password": "wrong-password"})
    events = (await client.get("/api/audit")).json()
    actions = [e["action"] for e in events]
    assert "POST /workspaces/{workspace_id}/projects" in actions
    assert "auth.login_failed" in actions and "auth.register" in actions
    proj = next(e for e in events if e["action"].endswith("/projects"))
    assert proj["actor"] == user["email"] and proj["detail"]["workspace_id"] == workspace["id"] and proj["status"] == 201
    assert all("password" not in str(e["detail"]) for e in events)
    assert len((await client.get("/api/audit", params={"action": "login_failed"})).json()) == 1

    await register_other_and_check_forbidden(client)


async def register_other_and_check_forbidden(client):
    await client.post("/api/users", json={"email": "eve@example.com", "name": "Eve", "password": "eve-password"})
    async with await _fresh() as eve:
        await eve.post("/api/auth/login", json={"email": "eve@example.com", "password": "eve-password"})
        assert (await eve.get("/api/audit")).status_code == 403


async def test_register_helper_still_works(client):
    assert (await register(client, "first@example.com"))["is_admin"]
