"""Several numeric targets at once: training, per-target scores, saved model, batch output and the script."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select
from test_codegen import metric_of, run_script

from conftest import load_experiment, make_dataset, make_experiment
from kerniq_api.models import Artifact, RunStatus
from kerniq_api.runtime import session
from kerniq_classic import train
from kerniq_classic.worker import predict, predict_file

STEPS = [{"type": "encode", "params": {"method": "onehot"}}, {"type": "scale", "params": {"method": "standard"}}]


@pytest.fixture
def homes(houses):
    rng = np.random.default_rng(2)
    return houses.assign(rent=houses["price"] / 250 + rng.normal(0, 20, len(houses)), tax=houses["size"] * 3 + rng.normal(0, 5, len(houses)))


@pytest.mark.parametrize("algorithm", ["random_forest_regressor", "hist_gradient_boosting_regressor"])
def test_several_targets_train_and_score_each(project, homes, algorithm, tmp_path):
    cfg = {"task": "regression", "algorithm": algorithm, "targets": ["price", "rent", "tax"], "seed": 4, "preprocessing": STEPS}
    exp_id = make_experiment(project, make_dataset(project, homes), "regression", algorithm,
                             **{k: v for k, v in cfg.items() if k not in ("task", "algorithm")})
    train.task_handler(exp_id, "t")
    exp = load_experiment(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    r = exp.results
    assert set(r["per_target"]) == {"price", "rent", "tax"} and r["per_target"]["tax"]["r2"] > 0.9
    assert r["multi_output"]["strategy"] == ("native" if algorithm == "random_forest_regressor" else "one model per target")
    assert "price" not in r["features_in"] and exp.metrics["test_r2"] > 0.5

    with session() as s:
        path = s.scalar(select(Artifact).where(Artifact.experiment_id == exp.id)).path
    rows = homes.drop(columns=["price", "rent", "tax"]).head(2)
    out = predict(path, rows.to_dict("records"))["predictions"]
    assert set(out[0]) == {"price", "rent", "tax"}
    src, dest = tmp_path / "in.csv", tmp_path / "out.parquet"
    rows.to_csv(src, index=False)
    predict_file(path, str(src), "csv", str(dest))
    got = pd.read_parquet(dest)
    assert {"prediction_price", "prediction_rent", "prediction_tax"} <= set(got.columns)
    assert got["prediction_rent"].iloc[0] == pytest.approx(joblib.load(path).predict(rows)[0]["rent"])

    script = run_script(cfg, homes, f"multi-{algorithm}")
    assert metric_of(script, "test", "rmse") == pytest.approx(exp.metrics["test_rmse"], rel=1e-5)
    assert metric_of(script, "test", "r2") == pytest.approx(exp.metrics["test_r2"], abs=1e-4)
