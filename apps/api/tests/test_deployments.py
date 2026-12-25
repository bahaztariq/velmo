import io
import uuid
import zipfile

from test_experiments import body, dataset, queued  # noqa: F401 - fixtures

from velmo_api import jobs
from velmo_api.models import Artifact, ArtifactKind, Experiment, RunStatus


async def _completed_run(client, project, dataset, db_session, tmp_path):  # noqa: F811
    exp = (await client.post(f"/api/projects/{project['id']}/experiments", json=body(dataset))).json()
    row = await db_session.get(Experiment, uuid.UUID(exp["id"]))
    row.status = RunStatus.completed
    row.results = {"features_in": ["age", "plan", "usage"]}
    model = tmp_path / "model.joblib"
    model.write_bytes(b"fake model")
    db_session.add(Artifact(experiment_id=row.id, kind=ArtifactKind.model, format="joblib", path=str(model), size_bytes=10, meta={}))
    await db_session.commit()
    return exp


async def test_deploy_serve_with_key_and_bundle(client, project, dataset, queued, db_session, tmp_path, monkeypatch):  # noqa: F811
    exp = await _completed_run(client, project, dataset, db_session, tmp_path)
    r = await client.post(f"/api/experiments/{exp['id']}/deployments", json={"name": "Churn API"})
    assert r.status_code == 201, r.text
    dep = r.json()
    key = dep["api_key"]
    assert key.startswith("vl_") and dep["key_prefix"] == key[:10] and dep["status"] == "active"
    listed = (await client.get(f"/api/projects/{project['id']}/deployments")).json()
    assert "api_key" not in listed[0]

    calls = []
    monkeypatch.setattr(jobs, "run_sync", lambda name, args, queue, timeout=90: calls.append((name, args, queue)) or {"predictions": ["no"]})
    url = f"/api/serve/{dep['id']}/predict"
    client.cookies.clear()  # the endpoint takes the key, not a login
    payload = {"rows": [{"age": 30, "plan": "pro", "usage": 2}]}
    assert (await client.post(url, json=payload)).status_code == 401
    assert (await client.post(url, json=payload, headers={"Authorization": "Bearer vl_wrong"})).status_code == 401
    assert (await client.post(f"/api/serve/{uuid.uuid4()}/predict", json=payload, headers={"X-API-Key": key})).status_code == 401
    r = await client.post(url, json=payload, headers={"Authorization": f"Bearer {key}"})
    assert r.status_code == 200 and r.json() == {"predictions": ["no"]}
    assert calls == [("velmo.classic.predict", [str(tmp_path / "model.joblib"), payload["rows"]], "classic-quick")]
    assert (await client.post(url, json={}, headers={"X-API-Key": key})).status_code == 422


async def test_stop_rotate_bundle_and_snippets(client, project, dataset, queued, db_session, tmp_path, monkeypatch):  # noqa: F811
    exp = await _completed_run(client, project, dataset, db_session, tmp_path)
    dep = (await client.post(f"/api/experiments/{exp['id']}/deployments", json={"name": "Churn API"})).json()
    monkeypatch.setattr(jobs, "run_sync", lambda *a, **k: {"predictions": [1]})
    assert (await client.patch(f"/api/deployments/{dep['id']}", json={"status": "stopped"})).json()["status"] == "stopped"
    url = f"/api/serve/{dep['id']}/predict"
    assert (await client.post(url, json={"rows": [{}]}, headers={"X-API-Key": dep["api_key"]})).status_code == 503
    await client.patch(f"/api/deployments/{dep['id']}", json={"status": "active"})
    new = (await client.post(f"/api/deployments/{dep['id']}/rotate-key")).json()
    assert (await client.post(url, json={"rows": [{}]}, headers={"X-API-Key": dep["api_key"]})).status_code == 401
    assert (await client.post(url, json={"rows": [{}]}, headers={"X-API-Key": new["api_key"]})).status_code == 200
    detail = (await client.get(f"/api/projects/{project['id']}/deployments")).json()[0]
    assert detail["requests"] == 1 and detail["last_used_at"]

    z = zipfile.ZipFile(io.BytesIO((await client.get(f"/api/deployments/{dep['id']}/bundle")).content))
    assert set(z.namelist()) == {"serve.py", "Dockerfile", "README.md", "example.json", "model.joblib"}
    assert "FROM velmo/worker-classic:" in z.read("Dockerfile").decode()
    assert "velmo_classic.worker" in z.read("serve.py").decode()
    compile(z.read("serve.py").decode(), "serve.py", "exec")
    assert '"age": null' in z.read("example.json").decode()
    snip = (await client.get(f"/api/deployments/{dep['id']}/snippets")).json()
    assert dep["id"] in snip["curl"] and "None" in snip["python"] and new["api_key"] not in str(snip)
    assert (await client.delete(f"/api/deployments/{dep['id']}")).status_code == 204


async def test_only_completed_runs_deploy(client, project, dataset, queued):  # noqa: F811
    exp = (await client.post(f"/api/projects/{project['id']}/experiments", json=body(dataset))).json()
    assert (await client.post(f"/api/experiments/{exp['id']}/deployments", json={"name": "x"})).status_code == 409


async def test_rate_limit_and_monitoring(client, project, dataset, queued, db_session, tmp_path, monkeypatch):  # noqa: F811
    exp = await _completed_run(client, project, dataset, db_session, tmp_path)
    dep = (await client.post(f"/api/experiments/{exp['id']}/deployments", json={"name": "Limited"})).json()
    assert dep["rate_limit"] == 60
    assert (await client.put(f"/api/deployments/{dep['id']}/rate-limit", json={"rate_limit": 3})).json()["rate_limit"] == 3

    def fake(name, args, queue, timeout=90):
        if args[1][0].get("age") == -1:
            raise ValueError("Missing input columns: plan")
        return {"predictions": ["no"] * len(args[1])}

    monkeypatch.setattr(jobs, "run_sync", fake)
    url, h = f"/api/serve/{dep['id']}/predict", {"X-API-Key": dep["api_key"]}
    # Served inputs are far from the training data (age 20..69), so drift should show up.
    rows = [{"age": 500 + i, "plan": "team", "usage": 0.5} for i in range(15)]
    codes = [(await client.post(url, json={"rows": rows}, headers=h)).status_code for _ in range(2)]
    codes.append((await client.post(url, json={"rows": [{"age": -1}]}, headers=h)).status_code)
    limited = await client.post(url, json={"rows": rows}, headers=h)
    assert codes == [200, 200, 422] and limited.status_code == 429 and limited.headers["retry-after"] == "60"

    m = (await client.get(f"/api/deployments/{dep['id']}/monitoring")).json()
    t = m["totals"]
    assert t["requests"] == 4 and t["errors"] == 1 and t["limited"] == 1 and t["rows"] == 30 and t["p95_ms"] is not None
    assert sum(b["ok"] for b in m["series"]) == 2 and m["recent_errors"][0]["error"].startswith("Prediction failed")
    drift = m["drift"]
    assert drift["available"] and drift["served_rows"] == 30
    age = next(c for c in drift["columns"] if c["column"] == "age")
    assert age["psi"] > 0.25

    # Without a limit, the same burst goes through.
    await client.put(f"/api/deployments/{dep['id']}/rate-limit", json={"rate_limit": None})
    assert (await client.post(url, json={"rows": rows}, headers=h)).status_code == 200
