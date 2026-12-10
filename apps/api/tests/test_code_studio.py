import uuid

import pytest
from test_experiments import CSV

from kerniq_api import jobs


@pytest.fixture
def sent(monkeypatch):
    calls = []

    class R:
        id = "task-1"

    monkeypatch.setattr(jobs.celery_app, "send_task", lambda name, args, queue: calls.append((name, args, queue)) or R())
    return calls


async def _ds(client, project):
    return (await client.post(f"/api/projects/{project['id']}/datasets", files={"file": ("churn.csv", CSV)})).json()


async def test_catalog_has_environments_and_templates(client, user):
    cat = (await client.get("/api/code/catalog")).json()
    assert {"classic", "torch", "tensorflow", "finetune"} <= set(cat["environments"])
    assert "train_sklearn" in cat["templates"] and "kerniq.load_dataset" in cat["templates"]["explore"]["code"]


async def test_script_crud_and_run_routes_to_its_environment(client, project, sent):
    ds = await _ds(client, project)
    url = f"/api/projects/{project['id']}/scripts"
    s = (await client.post(url, json={"name": "explore", "code": "print(1)", "environment": "torch", "dataset_ids": [ds["id"]]})).json()
    assert s["environment"] == "torch" and s["dataset_ids"] == [ds["id"]]
    s = (await client.put(f"/api/scripts/{s['id']}", json={**s, "code": "print(2)", "timeout_s": 60})).json()
    assert s["code"] == "print(2)" and s["timeout_s"] == 60
    assert len((await client.get(url)).json()) == 1
    r = await client.post(f"/api/scripts/{s['id']}/run")
    assert r.status_code == 201, r.text
    run = r.json()
    assert run["framework"] == "python" and run["status"] == "queued"
    assert sent == [("kerniq.script", [run["id"]], "torch")]
    detail = (await client.get(f"/api/experiments/{run['id']}")).json()
    assert detail["config"]["code"] == "print(2)" and detail["config"]["datasets"] == [ds["id"]]
    assert [x["id"] for x in (await client.get(f"/api/scripts/{s['id']}/runs")).json()] == [run["id"]]
    log = (await client.get(f"/api/experiments/{run['id']}/log")).json()
    assert log == {"text": "", "offset": 0, "done": False, "status": "queued", "error": "", "files": []}
    assert (await client.delete(f"/api/scripts/{s['id']}")).status_code == 204


@pytest.mark.parametrize("patch,msg", [
    ({"environment": "r-lang"}, "Environment"),
    ({"dataset_ids": [str(uuid.uuid4())]}, "this project"),
    ({"timeout_s": 1}, "timeout_s"),
])
async def test_script_validation(client, project, patch, msg):
    r = await client.post(f"/api/projects/{project['id']}/scripts", json={"name": "x", "code": "print(1)", **patch})
    assert r.status_code == 422 and msg in r.text


async def test_empty_script_does_not_run(client, project, sent):
    s = (await client.post(f"/api/projects/{project['id']}/scripts", json={"name": "x"})).json()
    assert (await client.post(f"/api/scripts/{s['id']}/run")).status_code == 422
    assert sent == []


async def test_scripts_cannot_be_created_as_plain_experiments(client, project):
    ds = await _ds(client, project)
    r = await client.post(f"/api/projects/{project['id']}/experiments",
                          json={"name": "x", "framework": "python", "task": "script", "algorithm": "classic", "dataset_id": ds["id"], "config": {}})
    assert r.status_code == 422
