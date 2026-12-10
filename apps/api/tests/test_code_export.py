import ast

from test_experiments import body, dataset, queued  # noqa: F401

from kerniq_api.netspec import TEMPLATES


async def test_classic_setup_code(client, project, dataset):  # noqa: F811
    cfg = {"preprocessing": [{"type": "impute", "params": {"strategy": "median"}}, {"type": "encode", "params": {"method": "onehot"}}],
           "params": {"n_estimators": 50, "max_features": "sqrt"}, "cv": {"folds": 3}}
    r = await client.post(f"/api/projects/{project['id']}/code", json=body(dataset, **cfg))
    assert r.status_code == 200, r.text
    out = r.json()
    ast.parse(out["code"])
    assert out["filename"] == "train_sklearn.py"
    assert "RandomForestClassifier" in out["code"] and "'max_features': 'sqrt'" in out["code"] and "churn.csv" in out["code"]
    assert out["config"]["preprocessing"] == cfg["preprocessing"]


async def test_setup_code_is_validated(client, project, dataset):  # noqa: F811
    r = await client.post(f"/api/projects/{project['id']}/code", json=body(dataset, target="nope"))
    assert r.status_code == 422


async def test_deep_setup_code_has_real_widths(client, project, dataset):  # noqa: F811
    for fw, marker in (("pytorch", "nn.Linear(5, 128)"), ("keras", "keras.Input(shape=(5,))")):
        b = {**body(dataset, layers=TEMPLATES["mlp"]["layers"], training={"optimizer": "nadam", "loss": "focal"}), "framework": fw, "algorithm": "mlp"}
        r = await client.post(f"/api/projects/{project['id']}/code", json=b)
        assert r.status_code == 200, r.text
        out = r.json()
        ast.parse(out["code"])
        assert out["input_shape"] == [5]  # age and usage, plus one-hot for the three plans
        assert marker in out["code"], out["code"][:2000]


async def test_saved_run_code(client, project, dataset, queued):  # noqa: F811
    exp = (await client.post(f"/api/projects/{project['id']}/experiments", json=body(dataset))).json()
    r = await client.get(f"/api/experiments/{exp['id']}/code")
    assert r.status_code == 200
    ast.parse(r.json()["code"])


async def test_pipeline_code(client, project, dataset):  # noqa: F811
    steps = [{"type": "impute", "params": {"strategy": "median"}}, {"type": "scale", "params": {"method": "robust"}}]
    r = await client.post(f"/api/projects/{project['id']}/pipelines/code", json={"dataset_id": dataset["id"], "steps": steps, "target": "churn"})
    assert r.status_code == 200, r.text
    code = r.json()["code"]
    ast.parse(code)
    assert "RobustScaler()" in code and "prepared_" in code and "KMeans" not in code
