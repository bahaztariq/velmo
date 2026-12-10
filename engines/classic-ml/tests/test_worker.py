import uuid
from pathlib import Path

import onnx  # noqa: F401
import pandas as pd
import pytest
from sqlalchemy import select

from conftest import make_dataset, make_experiment
from kerniq_api.models import Artifact
from kerniq_api.runtime import session
from kerniq_classic import export as exporters
from kerniq_classic import train, worker

STEPS = [{"type": "impute", "params": {}}, {"type": "encode", "params": {"method": "onehot"}},
         {"type": "scale", "params": {}}]


def _trained(project, df, task, algorithm, target):
    ds = make_dataset(project, df)
    exp_id = make_experiment(project, ds, task, algorithm, target=target, preprocessing=STEPS)
    train.task_handler(exp_id, "")
    with session() as s:
        return s.scalar(select(Artifact).where(Artifact.experiment_id == uuid.UUID(exp_id)))


def test_preview(churn, tmp_path):
    path = tmp_path / "c.csv"
    churn.to_csv(path, index=False)
    out = worker.preview(str(path), "csv", STEPS, "classification", "churn")
    assert out["before"]["shape"] == [400, 4]
    assert "plan_basic" in out["after"]["columns"] and "churn" in out["after"]["columns"]
    assert out["missing_after"] == 0


def test_predict_task(project, churn):
    art = _trained(project, churn, "classification", "logistic_regression", "churn")
    out = worker.predict(art.path, [{"age": 40, "plan": "pro", "usage": 5.0}])
    assert out["predictions"][0] in ("yes", "no")
    assert abs(sum(out["probabilities"][0].values()) - 1) < 1e-6


@pytest.mark.parametrize("algorithm", ["logistic_regression", "random_forest", "xgboost", "lightgbm"])
def test_onnx_export_matches(project, churn, algorithm):
    art = _trained(project, churn, "classification", algorithm, "churn")
    res = worker.export(str(art.id), "onnx")
    with session() as s:
        onnx_art = s.get(Artifact, uuid.UUID(res["artifact_id"]))
    agreement = exporters.verify_onnx(Path(art.path), Path(onnx_art.path), churn)
    assert agreement > 0.98


def test_onnx_regression(project, houses):
    art = _trained(project, houses, "regression", "ridge", "price")
    res = worker.export(str(art.id), "onnx")
    with session() as s:
        onnx_art = s.get(Artifact, uuid.UUID(res["artifact_id"]))
    assert exporters.verify_onnx(Path(art.path), Path(onnx_art.path), houses) > 0.98


def test_pickle_export(project, churn):
    import pickle

    art = _trained(project, churn, "classification", "decision_tree", "churn")
    res = worker.export(str(art.id), "pickle")
    with session() as s:
        p = s.get(Artifact, uuid.UUID(res["artifact_id"]))
    with open(p.path, "rb") as fh:
        assert pickle.load(fh).predict(pd.DataFrame(churn.head(3)))
