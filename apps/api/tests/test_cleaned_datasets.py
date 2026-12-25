"""Downloading a pipeline's result, or keeping it as a new dataset."""

import io
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import pytest

from velmo_api import jobs
from velmo_api.config import get_settings


@pytest.fixture
async def dataset(client, project):
    r = await client.post(f"/api/projects/{project['id']}/datasets", files={"file": ("churn.csv", b"age,plan\n30,basic\n40,pro\n")})
    return r.json()


@pytest.fixture
def worker(monkeypatch):
    calls = []

    def run_sync(name, args, queue, timeout):
        calls.append((name, queue, args))
        table = pa.table({"age": [30, 40]})
        out = args[-2]
        pacsv.write_csv(table, out) if args[-1] == "csv" else pq.write_table(table, out)
        return {"rows": 2, "columns": 1, "skipped": []}

    monkeypatch.setattr(jobs, "run_sync", run_sync)
    return calls


STEPS = [{"type": "drop_columns", "params": {"columns": ["plan"]}}]


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
async def test_download(client, project, dataset, worker, fmt):
    r = await client.post(f"/api/projects/{project['id']}/pipelines/export", json={"dataset_id": dataset["id"], "steps": STEPS, "format": fmt})
    assert r.status_code == 200, r.text
    assert f'filename="churn_cleaned.{fmt}"' in r.headers["content-disposition"]
    table = pacsv.read_csv(io.BytesIO(r.content)) if fmt == "csv" else pq.read_table(io.BytesIO(r.content))
    assert table.to_pydict() == {"age": [30, 40]}
    assert worker[0][:2] == ("velmo.classic.clean_file", "classic-quick")
    assert not list((get_settings().data_dir / "data" / "cache" / "cleaned").iterdir())  # nothing left behind


async def test_save_as_dataset(client, project, dataset, worker):
    url = f"/api/projects/{project['id']}"
    r = await client.post(f"{url}/pipelines/save-dataset", json={"dataset_id": dataset["id"], "steps": STEPS, "name": "Churn clean"})
    assert r.status_code == 201, r.text
    new = r.json()
    v = new["versions"][0]
    assert new["name"] == "Churn clean" and new["format"] == "parquet" and v["row_count"] == 2
    assert [c["name"] for c in v["profile"]["columns"]] == ["age"] and v["profile"]["source"] == {"type": "pipeline", "ref": "churn v1"}
    assert {d["id"] for d in (await client.get(f"{url}/datasets")).json()} == {dataset["id"], new["id"]}
    assert (await client.get(f"/api/datasets/{new['id']}/preview")).json()["rows"] == [[30], [40]]


@pytest.mark.parametrize("error,code,text", [(TimeoutError(), 504, "busy"), (ValueError("bad step"), 422, "bad step")])
async def test_failure_leaves_nothing(client, project, dataset, monkeypatch, error, code, text):
    def fail(*a):
        raise error

    monkeypatch.setattr(jobs, "run_sync", fail)
    url = f"/api/projects/{project['id']}"
    r = await client.post(f"{url}/pipelines/save-dataset", json={"dataset_id": dataset["id"], "steps": STEPS, "name": "x"})
    assert r.status_code == code and text in r.text
    assert len((await client.get(f"{url}/datasets")).json()) == 1
    assert [p.name for p in (Path(get_settings().data_dir) / "data" / "projects" / project["id"] / "datasets").iterdir()] == [dataset["id"]]
