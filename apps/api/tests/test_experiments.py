import uuid

import pytest

from kerniq_api import jobs

CSV = b"age,plan,usage,churn\n" + b"".join(
    f"{20 + i % 50},{['basic', 'pro', 'team'][i % 3]},{(i * 7) % 13 / 2},{'yes' if i % 4 == 0 else 'no'}\n".encode()
    for i in range(200))


@pytest.fixture
def queued(monkeypatch):
    sent = []
    monkeypatch.setattr(jobs, "enqueue_training", lambda exp_id, fw: sent.append((exp_id, fw)) or f"task-{len(sent)}")
    return sent


@pytest.fixture
async def dataset(client, project):
    r = await client.post(f"/api/projects/{project['id']}/datasets", files={"file": ("churn.csv", CSV)})
    assert r.status_code == 201, r.text
    return r.json()


def body(dataset, **cfg):
    return {"name": "rf", "task": "classification", "algorithm": "random_forest", "dataset_id": dataset["id"],
            "config": {"target": "churn", **cfg}}


async def test_catalog(client, user):
    r = await client.get("/api/catalog/classic")
    assert r.status_code == 200
    data = r.json()
    assert "xgboost" in data["algorithms"] and "smote" in data["preprocessing"]


async def test_create_queues_job(client, project, dataset, queued):
    r = await client.post(f"/api/projects/{project['id']}/experiments", json=body(dataset))
    assert r.status_code == 201, r.text
    exp = r.json()
    assert exp["status"] == "queued" and exp["dataset_version"] == 1
    assert queued == [(exp["id"], "sklearn")]
    listed = (await client.get(f"/api/projects/{project['id']}/experiments")).json()
    assert [e["id"] for e in listed] == [exp["id"]]


@pytest.mark.parametrize("cfg,msg", [
    ({"target": "nope"}, "isn't in the dataset"),
    ({"target": None}, "target"),
    ({"split": {"test_size": 0.6, "val_size": 0.4}}, "10%"),
    ({"preprocessing": [{"type": "rm -rf"}]}, "Unknown preprocessing"),
    ({"search": {"method": "bayesian", "space": {"bogus": [1]}}}, "no parameter"),
])
async def test_validation(client, project, dataset, queued, cfg, msg):
    r = await client.post(f"/api/projects/{project['id']}/experiments", json=body(dataset, **cfg))
    assert r.status_code == 422
    assert msg in r.text
    assert queued == []


async def test_wrong_task_for_algorithm(client, project, dataset, queued):
    b = body(dataset)
    b["algorithm"] = "ridge"
    r = await client.post(f"/api/projects/{project['id']}/experiments", json=b)
    assert r.status_code == 422 and "regression" in r.text


async def test_unbuilt_engine_rejected(client, project, dataset, queued):
    b = body(dataset)
    b["framework"] = "python"
    r = await client.post(f"/api/projects/{project['id']}/experiments", json=b)
    assert r.status_code == 422 and "isn't available" in r.text


async def test_queue_down_marks_failed(client, project, dataset, monkeypatch):
    def boom(*_):
        raise ConnectionError("redis unreachable")

    monkeypatch.setattr(jobs, "enqueue_training", boom)
    r = await client.post(f"/api/projects/{project['id']}/experiments", json=body(dataset))
    assert r.status_code == 201
    assert r.json()["status"] == "failed" and "redis unreachable" in r.json()["error"]


async def test_cancel_reproduce_delete(client, project, dataset, queued, monkeypatch):
    monkeypatch.setattr(jobs, "cancel", lambda task_id: None)
    exp = (await client.post(f"/api/projects/{project['id']}/experiments", json=body(dataset))).json()
    r = await client.delete(f"/api/experiments/{exp['id']}")
    assert r.status_code == 409
    r = await client.post(f"/api/experiments/{exp['id']}/cancel")
    assert r.json()["status"] == "cancelled"
    assert (await client.post(f"/api/experiments/{exp['id']}/cancel")).status_code == 409
    rerun = (await client.post(f"/api/experiments/{exp['id']}/reproduce")).json()
    assert rerun["parent_id"] == exp["id"] and rerun["config"] == exp["config"]
    assert (await client.delete(f"/api/experiments/{exp['id']}")).status_code == 204
    assert (await client.get(f"/api/experiments/{exp['id']}")).status_code == 404


async def test_metrics_series_and_compare(client, project, dataset, queued):
    from kerniq_api.db import get_session
    from kerniq_api.main import app
    from kerniq_api.models import ExperimentMetric

    exp = (await client.post(f"/api/projects/{project['id']}/experiments", json=body(dataset))).json()
    gen = app.dependency_overrides[get_session]()
    db = await gen.__anext__()
    for step, v in enumerate([0.5, 0.4, 0.3]):
        db.add(ExperimentMetric(experiment_id=uuid.UUID(exp["id"]), name="loss", step=step, value=v))
    await db.commit()
    await gen.aclose()
    series = (await client.get(f"/api/experiments/{exp['id']}/metrics")).json()
    assert series == {"loss": [[0, 0.5], [1, 0.4], [2, 0.3]]}
    r = await client.get("/api/experiments/compare", params={"ids": [exp["id"]]})
    assert r.status_code == 200 and r.json()[0]["id"] == exp["id"]


async def test_other_users_cannot_see(client, project, dataset, queued, monkeypatch):
    from conftest import register

    from kerniq_api.config import get_settings

    exp = (await client.post(f"/api/projects/{project['id']}/experiments", json=body(dataset))).json()
    monkeypatch.setattr(get_settings(), "allow_signup", True)
    client.cookies.clear()
    await register(client, email="eve@example.com", name="Eve")
    assert (await client.get(f"/api/experiments/{exp['id']}")).status_code == 404
    assert (await client.get(f"/api/experiments/{exp['id']}/metrics")).status_code == 404
    assert (await client.post(f"/api/experiments/{exp['id']}/cancel")).status_code == 404
    assert (await client.get(f"/api/datasets/{dataset['id']}/eda/summary")).status_code == 404


async def test_eda(client, project, dataset):
    base = f"/api/datasets/{dataset['id']}/eda"
    s = (await client.get(f"{base}/summary")).json()
    cols = {c["name"]: c for c in s["columns"]}
    assert cols["age"]["kind"] == "numeric" and cols["plan"]["kind"] == "categorical"
    assert s["rows_used"] == 200 and s["sampled"] is False
    h = (await client.get(f"{base}/histogram", params={"column": "age", "bins": 10})).json()
    assert sum(h["counts"]) == 200
    vc = (await client.get(f"{base}/value-counts", params={"column": "churn"})).json()
    assert {v["value"]: v["count"] for v in vc["values"]} == {"no": 150, "yes": 50}
    c = (await client.get(f"{base}/correlation")).json()
    assert c["columns"] == ["age", "usage"] and c["matrix"][0][0] == pytest.approx(1.0)
    sc = (await client.get(f"{base}/scatter", params={"x": "age", "y": "usage", "color": "churn"})).json()
    assert len(sc["x"]) == 200 and len(sc["color"]) == 200
    b = (await client.get(f"{base}/boxplot", params={"column": "usage", "by": "plan"})).json()
    assert len(b["groups"]) == 3
    o = (await client.get(f"{base}/outliers")).json()
    assert {r["column"] for r in o["columns"]} == {"age", "usage"}
    assert (await client.get(f"{base}/histogram", params={"column": "missing"})).status_code == 404


async def test_pipelines_crud(client, project, dataset):
    r = await client.post(f"/api/projects/{project['id']}/pipelines",
                          json={"name": "basic", "dataset_id": dataset["id"], "steps": [{"type": "impute", "params": {}}]})
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    r = await client.put(f"/api/pipelines/{pid}", json={"name": "basic2", "steps": [{"type": "scale"}]})
    assert r.json()["name"] == "basic2"
    assert (await client.post(f"/api/projects/{project['id']}/pipelines",
                              json={"name": "x", "steps": [{"type": "nope"}]})).status_code == 422
    assert (await client.delete(f"/api/pipelines/{pid}")).status_code == 204


async def test_pipeline_preview_uses_worker(client, project, dataset, monkeypatch):
    calls = []
    monkeypatch.setattr(jobs, "run_sync", lambda name, args, queue, timeout: calls.append((name, queue)) or {"ok": 1})
    r = await client.post(f"/api/projects/{project['id']}/pipelines/preview",
                          json={"dataset_id": dataset["id"], "steps": []})
    assert r.json() == {"ok": 1} and calls == [("kerniq.classic.preview", "classic")]


async def test_notifications(client, user):
    assert (await client.get("/api/notifications")).json() == []
    assert (await client.post("/api/notifications/read-all")).status_code == 204


async def test_eda_plot_endpoints(client, project, dataset):
    base = f"/api/datasets/{dataset['id']}/eda"
    for path, params in [("kde", {"column": "age", "by": "churn"}), ("violin", {"column": "usage", "by": "plan"}),
                         ("ecdf", {"column": "age"}), ("strip", {"column": "age", "by": "plan"}),
                         ("bar", {"x": "plan", "y": "usage", "hue": "churn"}), ("line", {"x": "age", "y": "usage"}),
                         ("regression", {"x": "age", "y": "usage"}), ("joint", {"x": "age", "y": "usage"}),
                         ("pair", {"columns": ["age", "usage"], "hue": "churn"}), ("cluster-correlation", {})]:
        r = await client.get(f"{base}/{path}", params=params)
        assert r.status_code == 200, (path, r.text)
    assert (await client.get(f"{base}/pair", params={"columns": ["age", "plan"]})).status_code == 422


@pytest.mark.parametrize("cfg,msg", [
    ({"split": {"method": "time"}}, "time split"),
    ({"split": {"method": "group", "group_by": "nope"}}, "isn't in the dataset"),
    ({"cv": {"strategy": "group", "folds": 3}}, "group split"),
    ({"cv": {"folds": 3, "metric": "r2"}}, "isn't a classification metric"),
])
async def test_split_and_cv_validation(client, project, dataset, queued, cfg, msg):
    r = await client.post(f"/api/projects/{project['id']}/experiments", json=body(dataset, **cfg))
    assert r.status_code == 422 and msg in r.text, r.text


async def test_time_split_accepted(client, project, dataset, queued):
    r = await client.post(f"/api/projects/{project['id']}/experiments",
                          json=body(dataset, split={"method": "time", "order_by": "age"}, cv={"folds": 3, "metric": "balanced_accuracy"}))
    assert r.status_code == 201, r.text


async def test_automl_is_accepted_and_checked(client, project, dataset, queued):
    url = f"/api/projects/{project['id']}/experiments"
    ok = {**body(dataset), "algorithm": "automl", "name": "auto"}
    ok["config"]["automl"] = {"algorithms": ["random_forest", "logistic_regression"], "time_budget_s": 120}
    assert (await client.post(url, json=ok)).status_code == 201
    bad = {**ok, "config": {**ok["config"], "automl": {"algorithms": ["ridge"]}}}
    assert "isn't a classification algorithm" in (await client.post(url, json=bad)).text
    assert "automl_candidates" in (await client.get("/api/catalog/classic")).json()


async def test_join_step_paths_come_from_the_server(client, project, dataset, queued, workspace):
    other = (await client.post(f"/api/projects/{project['id']}/datasets",
                               files={"file": ("plans.csv", b"plan,price\nbasic,1\npro,2\nteam,3\n")})).json()
    step = {"type": "join", "params": {"dataset": other["id"], "left_on": "plan", "_path": "/etc/passwd", "_format": "csv"}}
    r = await client.post(f"/api/projects/{project['id']}/experiments", json=body(dataset, preprocessing=[step], features=["age", "price"]))
    assert r.status_code == 201, r.text
    p = r.json()["config"]["preprocessing"][0]["params"]
    assert p["_path"] != "/etc/passwd" and p["_path"].endswith("plans.csv") and p["_name"] == "plans"

    # A dataset from another project can't be joined.
    p2 = (await client.post(f"/api/workspaces/{workspace['id']}/projects", json={"name": "Other", "category": "classic_ml"})).json()
    far = (await client.post(f"/api/projects/{p2['id']}/datasets", files={"file": ("x.csv", b"plan,y\nbasic,1\n")})).json()
    step["params"]["dataset"] = far["id"]
    r = await client.post(f"/api/projects/{project['id']}/experiments", json=body(dataset, preprocessing=[step]))
    assert r.status_code == 422 and "isn't in this project" in r.text


async def test_forecasting_needs_a_date_column_and_a_sane_horizon(client, project, queued):
    csv = b"day,sales\n" + b"".join(f"2024-01-{d:02d},{d * 3}\n".encode() for d in range(1, 31))
    ds = (await client.post(f"/api/projects/{project['id']}/datasets", files={"file": ("sales.csv", csv)})).json()

    def fc(**f):
        return {"name": "f", "task": "forecasting", "algorithm": "ets", "dataset_id": ds["id"],
                "config": {"target": "sales", "forecast": {"date_column": "day", "horizon": 7, **f}}}

    url = f"/api/projects/{project['id']}/experiments"
    assert (await client.post(url, json=fc())).status_code == 201
    for bad, msg in (({"date_column": None}, "date column"), ({"date_column": "nope"}, "isn't in the dataset"),
                     ({"horizon": 0}, "Horizon"), ({"interval": 1.2}, "Interval"), ({"frequency": "fortnightly"}, "Frequency")):
        r = await client.post(url, json=fc(**bad))
        assert r.status_code == 422 and msg in r.text, (bad, r.text)
    r = await client.post(url, json={**fc(), "algorithm": "random_forest"})
    assert r.status_code == 422


async def test_several_targets_are_checked(client, project, queued):
    csv = b"a,b,y1,y2\n" + b"".join(f"{i},{i % 7},{i * 2},{i % 5}\n".encode() for i in range(40))
    ds = (await client.post(f"/api/projects/{project['id']}/datasets", files={"file": ("multi.csv", csv)})).json()
    url = f"/api/projects/{project['id']}/experiments"

    def mt(algorithm="random_forest_regressor", task="regression", **cfg):
        return {"name": "m", "task": task, "algorithm": algorithm, "dataset_id": ds["id"], "config": {"targets": ["y1", "y2"], **cfg}}

    assert (await client.post(url, json=mt())).status_code == 201
    for b, msg in ((mt(targets=["y1"]), "at least two"), (mt(task="classification", algorithm="random_forest"), "regression"),
                   (mt(algorithm="voting_regressor"), "ensembles"), (mt(targets=["y1", "nope"]), "not in the dataset"),
                   (mt(features=["a", "y1"]), "is a target"), (mt(search={"method": "random", "space": {"max_depth": {"min": 1, "max": 3}}}), "Search"),
                   (mt(preprocessing=[{"type": "encode", "params": {"method": "target"}}]), "don't learn from the target")):
        r = await client.post(url, json=b)
        assert r.status_code == 422 and msg in r.text, (msg, r.text)
