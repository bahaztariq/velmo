import uuid

import pytest
from test_experiments import dataset, queued  # noqa: F401 - fixtures

from kerniq_api import jobs
from kerniq_api.netspec import TEMPLATES

MLP = TEMPLATES["mlp"]["layers"]


def dl(ds, framework="pytorch", layers=MLP, **training):
    return {"name": "net", "framework": framework, "task": "classification", "algorithm": "mlp", "dataset_id": ds["id"],
            "config": {"target": "churn", "layers": layers, "training": training}}


async def test_deep_catalog_and_check(client, user):
    cat = (await client.get("/api/catalog/deep")).json()
    assert "conv2d" in cat["layers"] and "lenet" in cat["templates"]
    ok = (await client.post("/api/netspec/check", json={"layers": TEMPLATES["lenet"]["layers"], "input_shape": [1, 32, 32], "n_outputs": 10})).json()
    assert ok["ok"] and ok["total_params"] == 61706  # the classic LeNet-5 count
    bad = (await client.post("/api/netspec/check", json={"layers": TEMPLATES["lenet"]["layers"], "input_shape": [20], "n_outputs": 10})).json()
    assert not bad["ok"] and bad["index"] == 0 and "image-shaped" in bad["error"]


@pytest.mark.parametrize("fw", ["pytorch", "keras"])
async def test_deep_queues_on_engine(client, project, dataset, queued, fw):  # noqa: F811
    r = await client.post(f"/api/projects/{project['id']}/experiments", json=dl(dataset, fw))
    assert r.status_code == 201, r.text
    assert queued == [(r.json()["id"], fw)]


@pytest.mark.parametrize("layers,training,msg", [
    ([{"type": "conv2d"}, {"type": "output"}], {}, "image-shaped"),
    ([{"type": "dense"}], {}, "Output head"),
    (MLP, {"optimizer": "magic"}, "Optimizer"),
    (MLP, {"epochs": 0}, "Epochs"),
    (MLP, {"loss": "mae"}, "isn't a classification loss"),
    (MLP, {"init": "zeros"}, "Weight init"),
    (MLP, {"class_weight": "inverse"}, "Class weight"),
])
async def test_deep_validation(client, project, dataset, queued, layers, training, msg):  # noqa: F811
    r = await client.post(f"/api/projects/{project['id']}/experiments", json=dl(dataset, layers=layers, **training))
    assert r.status_code == 422 and msg in r.text, r.text
    assert queued == []


async def test_radam_is_torch_only(client, project, dataset, queued):  # noqa: F811
    url = f"/api/projects/{project['id']}/experiments"
    assert (await client.post(url, json=dl(dataset, "pytorch", optimizer="radam", loss="focal", init="orthogonal"))).status_code == 201
    r = await client.post(url, json=dl(dataset, "keras", optimizer="radam"))
    assert r.status_code == 422 and "PyTorch only" in r.text


async def test_pause_and_resume(client, project, dataset, queued, db_session):  # noqa: F811
    from kerniq_api.models import Experiment, RunStatus

    exp = (await client.post(f"/api/projects/{project['id']}/experiments", json=dl(dataset))).json()
    assert (await client.post(f"/api/experiments/{exp['id']}/pause")).status_code == 409  # queued, not running yet
    row = await db_session.get(Experiment, uuid.UUID(exp["id"]))
    row.status = RunStatus.running
    await db_session.commit()
    r = await client.post(f"/api/experiments/{exp['id']}/pause")
    assert r.status_code == 200 and r.json()["status"] == "paused"
    r = await client.post(f"/api/experiments/{exp['id']}/resume")
    assert r.status_code == 200 and r.json()["status"] == "queued"
    assert len(queued) == 2


async def test_export_routing(client, project, dataset, queued, db_session, monkeypatch):  # noqa: F811
    from kerniq_api.models import Artifact, ArtifactKind

    exp = (await client.post(f"/api/projects/{project['id']}/experiments", json=dl(dataset))).json()
    art = Artifact(experiment_id=uuid.UUID(exp["id"]), kind=ArtifactKind.model, format="pt", path="/tmp/x.pt", size_bytes=1, meta={})
    db_session.add(art)
    await db_session.commit()
    calls = []
    monkeypatch.setattr(jobs, "run_sync", lambda name, args, queue, timeout=90: calls.append((name, queue)) or {"artifact_id": str(art.id)})
    assert (await client.post(f"/api/artifacts/{art.id}/export", json={"format": "savedmodel"})).status_code == 422
    assert (await client.post(f"/api/artifacts/{art.id}/export", json={"format": "safetensors"})).status_code == 200
    assert calls == [("kerniq.torch.export", "torch")]


async def test_architectures_crud(client, project):
    base = f"/api/projects/{project['id']}/architectures"
    r = await client.post(base, json={"name": "cnn", "framework": "keras", "graph": {"input": "image", "layers": TEMPLATES["small_cnn"]["layers"]}})
    assert r.status_code == 201, r.text
    a = r.json()
    assert (await client.post(base, json={"name": "x", "graph": {"layers": [{"type": "warp"}]}})).status_code == 422
    assert (await client.put(f"/api/architectures/{a['id']}", json={**a, "name": "cnn v2"})).json()["name"] == "cnn v2"
    assert [x["name"] for x in (await client.get(base)).json()] == ["cnn v2"]
    assert (await client.delete(f"/api/architectures/{a['id']}")).status_code == 204
    assert (await client.get(base)).json() == []
