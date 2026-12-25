import uuid
from pathlib import Path

import numpy as np
import onnx  # noqa: F401
import pandas as pd
import pytest
from sqlalchemy import select

from conftest import make_dataset, make_experiment
from velmo_api.models import Artifact
from velmo_api.runtime import session
from velmo_classic import export as exporters
from velmo_classic import train, worker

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
    out = worker.preview(str(path), "csv", STEPS, "churn")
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


def _table(tmp_path, n=60):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"city": rng.choice(["Rabat", "Fes", None], n), "amount": rng.normal(50, 5, n),
                       "joined": pd.date_range("2024-01-01", periods=n), "tags": [["a", "b"]] * n, "y": rng.choice(["yes", "no"], n)})
    df.loc[0, "amount"], df.loc[1, "amount"], df.loc[2, "joined"] = 9999, None, pd.NaT
    df.to_parquet(tmp_path / "t.parquet")
    return df, str(tmp_path / "t.parquet")


def test_preview_changes_only_what_the_steps_change(tmp_path):
    df, path = _table(tmp_path)
    out = worker.preview(path, "parquet", [], "y")
    assert out["after"]["columns"] == out["before"]["columns"] and out["after"]["rows"] == out["before"]["rows"]
    assert out["missing_after"] == int(df.isna().sum().sum())
    row = out["after"]["rows"][2]
    assert row["joined"] is None and row["tags"] == "['a', 'b']" and out["after"]["rows"][3]["joined"] == "2024-01-04"


def test_preview_shows_removed_outliers_and_names_skipped_steps(tmp_path):
    _, path = _table(tmp_path)
    steps = [{"type": "remove_outliers", "params": {"columns": ["amount"]}}, {"type": "smote", "params": {}}]
    out = worker.preview(path, "parquet", steps, "y")
    assert out["after"]["shape"][0] < 60 and max(r["amount"] or 0 for r in out["after"]["rows"]) < 100
    assert out["skipped"] == ["Balance classes"]


def test_target_based_steps_handle_numeric_targets_with_gaps(tmp_path):
    _, path = _table(tmp_path)
    out = worker.preview(path, "parquet", [{"type": "encode", "params": {"columns": ["city"], "method": "target"}}], "amount")
    assert isinstance(out["after"]["rows"][0]["city"], float) and out["after"]["shape"][0] == 60


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_clean_file_writes_every_row(tmp_path, fmt):
    df, path = _table(tmp_path)
    out = tmp_path / f"out.{fmt}"
    steps = [{"type": "drop_columns", "params": {"columns": ["tags"]}}, {"type": "impute", "params": {"strategy": "median"}},
             {"type": "scale", "params": {"columns": ["amount"]}}]
    res = worker.clean_file(path, "parquet", steps, "y", str(out), fmt)
    got = pd.read_csv(out) if fmt == "csv" else pd.read_parquet(out)
    assert res == {"rows": 60, "columns": 4, "skipped": []} and got.shape == (60, 4)
    assert got["amount"].notna().all() and abs(got["amount"].mean()) < 1e-6
    assert got["y"].tolist() == df["y"].tolist() and set(got["city"].dropna()) == {"Rabat", "Fes"}


def test_clean_file_keeps_columns_that_mix_numbers_and_text(tmp_path):
    (tmp_path / "m.json").write_text('[{"a": 1, "b": 2}, {"a": "x", "b": 3}, {"a": null, "b": 4}]')
    worker.clean_file(str(tmp_path / "m.json"), "json", [], None, str(tmp_path / "m.parquet"), "parquet")
    got = pd.read_parquet(tmp_path / "m.parquet")["a"]
    assert got[:2].tolist() == ["1", "x"] and pd.isna(got[2])


def test_clean_file_refuses_an_empty_result(tmp_path):
    _, path = _table(tmp_path)
    with pytest.raises(ValueError, match="no rows"):
        worker.clean_file(path, "parquet", [{"type": "filter_rows", "params": {"query": "amount < 0"}}], None, str(tmp_path / "x.csv"), "csv")
