"""Velmo was called Kerniq. An updated install must keep its sessions, tokens, secrets, queued jobs and models."""

import hashlib
import uuid

from velmo_api.config import get_settings
from velmo_api.deps import LEGACY_SESSION_COOKIE, SESSION_COOKIE


async def test_a_session_from_before_the_rename_still_works(client, user):
    token = client.cookies[SESSION_COOKIE]
    client.cookies.clear()
    client.cookies.set(LEGACY_SESSION_COOKIE, token)
    assert (await client.get("/api/auth/me")).json()["email"] == user["email"]
    assert (await client.post("/api/auth/logout")).status_code == 204
    client.cookies.set(LEGACY_SESSION_COOKIE, token)
    assert (await client.get("/api/auth/me")).status_code == 401  # signing out ends the old session too


async def test_a_token_made_before_the_rename_still_works(client, user, db_session):
    from velmo_api.models import ApiToken

    raw = "kq_made-by-kerniq"
    db_session.add(ApiToken(user_id=uuid.UUID(user["id"]), name="old", token_hash=hashlib.sha256(raw.encode()).hexdigest(), prefix=raw[:10]))
    await db_session.commit()
    client.cookies.clear()
    assert (await client.get("/api/auth/me", headers={"Authorization": f"Bearer {raw}"})).status_code == 200


def test_secrets_sealed_before_the_rename_still_open(monkeypatch):
    from velmo_api import secretbox

    monkeypatch.setattr(get_settings(), "secret_key", "fixed-key")
    sealed_by_kerniq = "gAAAAABrLlpZFrV760C-9txhVxxzGl6wFK72q_Yo1RZc3gNQ3OMMe8DN-Uk7VA0h5g4GU8n1FV363WFx2rXsTfnE41TX8TFEQA=="
    assert secretbox.open_(sealed_by_kerniq) == "db-password"


def test_jobs_queued_before_the_rename_still_run():
    from velmo_api import scriptrun
    from velmo_api.jobs import accept_legacy_names, celery_app

    accept_legacy_names(celery_app)
    assert celery_app.tasks["kerniq.script"] is celery_app.tasks["velmo.script"]
    assert celery_app.tasks["kerniq.script"].name == scriptrun.script_task.name


async def test_local_models_hint_shows_where_this_install_keeps_its_data(client, user, monkeypatch):
    monkeypatch.setattr(get_settings(), "host_home", "/home/ada/.kerniq")
    assert (await client.get("/api/models/local-folders")).json()["host_hint"] == "/home/ada/.kerniq/models/local"
