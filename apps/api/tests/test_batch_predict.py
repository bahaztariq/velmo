"""Batch predictions become a new dataset in the run's project."""

import pyarrow as pa
import pyarrow.parquet as pq
from test_deployments import _completed_run
from test_experiments import body, dataset, queued  # noqa: F401 - fixtures

from kerniq_api import jobs


async def test_predict_file_and_dataset(client, project, dataset, queued, db_session, tmp_path, monkeypatch):  # noqa: F811
    exp = await _completed_run(client, project, dataset, db_session, tmp_path)
    calls = []

    def fake(name, args, queue, timeout=90):
        calls.append((name, args[2], queue))
        pq.write_table(pa.table({"age": [30, 40], "prediction": ["no", "yes"]}), args[3])
        return {"rows": 2}

    monkeypatch.setattr(jobs, "run_sync", fake)
    r = await client.post(f"/api/experiments/{exp['id']}/predict-batch", files={"file": ("new.csv", b"age,plan,usage\n30,pro,1\n40,basic,2\n")})
    assert r.status_code == 201, r.text
    out = r.json()
    assert out["format"] == "parquet" and out["versions"][0]["row_count"] == 2 and "new predictions" in out["name"]
    r = await client.post(f"/api/experiments/{exp['id']}/predict-batch", data={"dataset_id": dataset["id"], "name": "Scored churn"})
    assert r.status_code == 201 and r.json()["name"] == "Scored churn"
    assert [c[0] for c in calls] == ["kerniq.classic.predict_file"] * 2 and calls[1][1] == "csv"
    assert (await client.post(f"/api/experiments/{exp['id']}/predict-batch")).status_code == 422


async def test_predict_explain_flag(client, project, dataset, queued, db_session, tmp_path, monkeypatch):  # noqa: F811
    exp = await _completed_run(client, project, dataset, db_session, tmp_path)
    seen = []
    monkeypatch.setattr(jobs, "run_sync", lambda name, args, queue, timeout=90: seen.append(args) or {"predictions": ["no"]})
    await client.post(f"/api/experiments/{exp['id']}/predict", json={"rows": [{"age": 1}], "explain": True})
    await client.post(f"/api/experiments/{exp['id']}/predict", json={"rows": [{"age": 1}]})
    assert seen[0][2] is True and len(seen[1]) == 2
