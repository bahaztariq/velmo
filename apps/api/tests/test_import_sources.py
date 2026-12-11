"""File links, SQL databases, S3 and scheduled refreshes."""

import asyncio
import threading
from datetime import UTC, datetime, timedelta
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from kerniq_api import fetchers, imports, jobs
from kerniq_api.models import DatasetImport


async def _wait(client, job_id, want=("completed", "failed")):
    for _ in range(200):
        job = (await client.get(f"/api/imports/{job_id}")).json()
        if job["status"] in want:
            return job
        await asyncio.sleep(0.05)
    raise AssertionError("import did not finish")


@pytest.fixture
def web(tmp_path):
    (tmp_path / "sales.csv").write_text("region,amount\nnorth,1\nsouth,2\n")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", tmp_path
    srv.shutdown()


async def test_url_import_and_refresh_adds_a_version(client, project, web, monkeypatch):
    monkeypatch.setattr(imports, "_check_host", lambda host: None)  # the test server is on localhost
    base, root = web
    r = await client.post(f"/api/projects/{project['id']}/imports", json={"source": "url", "ref": f"{base}/sales.csv"})
    assert r.status_code == 202, r.text
    job = await _wait(client, r.json()["id"])
    assert job["status"] == "completed", job["message"]
    ds = (await client.get(f"/api/datasets/{job['dataset_id']}")).json()
    assert ds["name"] == "sales" and ds["format"] == "csv" and ds["versions"][0]["row_count"] == 2

    (root / "sales.csv").write_text("region,amount\nnorth,1\nsouth,2\neast,3\n")
    r = await client.post(f"/api/imports/{job['id']}/run")
    assert r.status_code == 202
    job = await _wait(client, job["id"])
    ds = (await client.get(f"/api/datasets/{job['dataset_id']}")).json()
    assert [v["row_count"] for v in ds["versions"]] == [2, 3] and "version 2" in job["message"]


@pytest.mark.parametrize("host", ["127.0.0.1", "169.254.169.254", "localhost"])
def test_url_import_refuses_this_machine_and_metadata(host):
    with pytest.raises(imports.ImportError_, match="isn't allowed"):
        imports._check_host(host)


async def test_url_must_be_http(client, project):
    r = await client.post(f"/api/projects/{project['id']}/imports", json={"source": "url", "ref": "file:///etc/passwd"})
    assert r.status_code == 400


async def test_sql_import_keeps_the_password_secret(client, project, monkeypatch, tmp_path):
    seen = {}

    def fake_run_sync(name, args, queue, timeout):
        _kind, params, dest = args
        seen.update(name=name, queue=queue, url=params["url"])
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.table({"id": [1, 2, 3], "total": [9.5, 3.0, 1.0]}), dest)
        return {"path": dest, "rows": 3, "truncated": False}

    monkeypatch.setattr(jobs, "run_sync", fake_run_sync)
    body = {"source": "sql", "connection": "postgresql://ana:s3cret-pw@db.internal:5432/shop",
            "query": "SELECT id, total FROM orders", "name": "orders", "refresh_hours": 24}
    r = await client.post(f"/api/projects/{project['id']}/imports", json=body)
    assert r.status_code == 202, r.text
    assert "s3cret-pw" not in r.text and r.json()["ref"] == "postgresql://ana@db.internal:5432/shop"
    job = await _wait(client, r.json()["id"])
    assert job["status"] == "completed", job["message"]
    assert seen == {"name": "kerniq.fetch", "queue": "classic", "url": body["connection"]}  # only the worker sees it
    assert job["refresh_hours"] == 24 and job["next_refresh_at"] and job["has_secret"]
    listed = (await client.get(f"/api/projects/{project['id']}/imports")).text
    assert "s3cret-pw" not in listed

    r = await client.patch(f"/api/imports/{job['id']}", json={"refresh_hours": None})
    assert r.json()["refresh_hours"] is None and r.json()["next_refresh_at"] is None


@pytest.mark.parametrize("body,msg", [
    ({"connection": "sqlite:////etc/x.db", "query": "select 1"}, "PostgreSQL"),
    ({"connection": "postgresql://u:p@h/db", "query": "DELETE FROM orders"}, "SELECT"),
    ({"connection": "postgresql://u:p@h/db", "query": "select 1; drop table orders"}, "only read"),
])
async def test_sql_import_validation(client, project, body, msg):
    r = await client.post(f"/api/projects/{project['id']}/imports", json={"source": "sql", **body})
    assert r.status_code == 400 and msg in r.text


async def test_s3_import_runs_on_worker(client, project, monkeypatch):
    calls = []

    def fake_run_sync(name, args, queue, timeout):
        kind, params, dest = args
        calls.append((kind, params["bucket"], params["key"], params["access_key"], params.get("endpoint")))
        Path(dest).write_text("a,b\n1,2\n")
        return {"path": dest, "bytes": 8}

    monkeypatch.setattr(jobs, "run_sync", fake_run_sync)
    r = await client.post(f"/api/projects/{project['id']}/imports", json={
        "source": "s3", "ref": "s3://lake/raw/2026/points.csv", "access_key": "AK", "secret_key": "SK",
        "endpoint": "https://minio.example.com"})
    assert r.status_code == 202, r.text and "SK" not in r.text
    job = await _wait(client, r.json()["id"])
    assert job["status"] == "completed", job["message"]
    assert calls == [("s3", "lake", "raw/2026/points.csv", "AK", "https://minio.example.com")]


async def test_scheduler_starts_due_imports(client, project, db_session, monkeypatch):
    started = []
    monkeypatch.setattr(imports, "start", started.append)
    import uuid

    job = DatasetImport(project_id=uuid.UUID(project["id"]), source="url", ref="https://example.com/a.csv", options={},
                        created_by=uuid.UUID((await client.get("/api/auth/me")).json()["id"]), status="completed",
                        refresh_hours=1, next_refresh_at=datetime.now(UTC) - timedelta(minutes=1))
    db_session.add(job)
    await db_session.commit()
    assert await imports.refresh_due() == 1 and started == [job.id]
    assert await imports.refresh_due() == 0  # not started twice


def test_query_check():
    fetchers.check_query("WITH t AS (SELECT 1) SELECT * FROM t WHERE note = 'delete me'")
    with pytest.raises(ValueError):
        fetchers.check_query("update t set a = 1")
