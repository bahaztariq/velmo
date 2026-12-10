"""The generated script must reproduce the worker's numbers on the same data and seed."""

import re
import subprocess
import sys

import numpy as np
import pytest

from conftest import _tmp, load_experiment, make_dataset, make_experiment
from kerniq_api.catalog import PREPROCESSING_STEPS
from kerniq_api.codegen import classic_script
from kerniq_api.models import RunStatus
from kerniq_classic import train

PREPROCESSING_STAGE = {k: v["stage"] for k, v in PREPROCESSING_STEPS.items()}


def run_script(cfg, df, tmp_name):
    data = _tmp / f"{tmp_name}.csv"
    df.to_csv(data, index=False)
    script = _tmp / f"{tmp_name}.py"
    script.write_text(classic_script(cfg))
    res = subprocess.run([sys.executable, str(script), str(data)], capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stdout


def metric_of(out, split, metric):
    m = re.search(rf"^{split}: .*?{metric} (-?[\d.]+)", out, re.M)
    assert m, out
    return float(m.group(1))


CLASSIFY = [
    ("logistic_regression", [{"type": "impute", "params": {"strategy": "median"}}, {"type": "encode", "params": {"method": "onehot"}},
                             {"type": "scale", "params": {"method": "standard"}}], {}, {}),
    ("random_forest", [{"type": "drop_duplicates"}, {"type": "create_feature", "params": {"name": "u2", "expression": "usage * 2"}},
                       {"type": "impute", "params": {"strategy": "knn", "k": 3}}, {"type": "encode", "params": {"method": "frequency"}},
                       {"type": "clip_outliers", "params": {"method": "zscore", "factor": 2}}, {"type": "smote", "params": {"method": "smote"}}],
     {"n_estimators": 50}, {"folds": 3}),
    ("hist_gradient_boosting", [{"type": "impute", "params": {"strategy": "constant", "fill_value": "0", "add_indicator": True}},
                                {"type": "encode", "params": {"method": "target"}}, {"type": "power_transform", "params": {"method": "quantile-normal"}},
                                {"type": "remove_outliers", "params": {"method": "iqr"}}], {"max_iter": 50}, {}),
    ("svm", [{"type": "impute", "params": {"strategy": "mean"}}, {"type": "encode", "params": {"method": "ordinal"}},
             {"type": "polynomial", "params": {"degree": 2}}, {"type": "select_features", "params": {"method": "f_test", "k": 4}},
             {"type": "scale", "params": {"method": "robust"}}], {"C": 2.0}, {}),
]


@pytest.mark.parametrize("algorithm,steps,params,cv", CLASSIFY)
def test_classification_script_matches_worker(project, churn, algorithm, steps, params, cv):
    cfg = {"task": "classification", "algorithm": algorithm, "target": "churn", "preprocessing": steps, "params": params, "cv": cv, "seed": 7}
    exp_id = _make(project, churn, cfg)
    train.task_handler(exp_id, "t")
    exp = load_experiment(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    out = run_script(cfg, churn, f"cls-{algorithm}")
    assert metric_of(out, "test", "accuracy") == pytest.approx(exp.metrics["test_accuracy"], abs=1e-4)
    assert metric_of(out, "val", "accuracy") == pytest.approx(exp.metrics["val_accuracy"], abs=1e-4)
    if cv:
        m = re.search(r"cv f1_weighted: (-?[\d.]+)", out)
        assert float(m.group(1)) == pytest.approx(exp.metrics["cv_f1_weighted_mean"], abs=1e-4)


def _make(project, df, cfg):
    rest = {k: v for k, v in cfg.items() if k not in ("task", "algorithm")}
    return make_experiment(project, make_dataset(project, df), cfg["task"], cfg["algorithm"], **rest)


@pytest.mark.parametrize("split,search", [
    ({"method": "time", "order_by": "size"}, {}),
    ({"method": "group", "group_by": "rooms"}, {"method": "grid", "space": {"alpha": [0.1, 1.0, 10.0]}}),
    ({"method": "random", "val_size": 0}, {"method": "random", "n_trials": 4, "space": {"alpha": {"min": 0.01, "max": 10}}}),
])
def test_regression_script_matches_worker(project, houses, split, search):
    cfg = {"task": "regression", "algorithm": "ridge", "target": "price", "seed": 3, "split": split, "search": search,
           "preprocessing": [{"type": "encode", "params": {"method": "onehot", "drop": "first"}},
                             {"type": "binning", "params": {"columns": ["rooms"], "n_bins": 3}},
                             {"type": "scale", "params": {"method": "minmax"}}]}
    exp_id = _make(project, houses, cfg)
    train.task_handler(exp_id, "t")
    exp = load_experiment(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    out = run_script(cfg, houses, f"reg-{split['method']}")
    assert metric_of(out, "test", "rmse") == pytest.approx(exp.metrics["test_rmse"], rel=1e-5)
    assert metric_of(out, "train", "r2") == pytest.approx(exp.metrics["train_r2"], abs=1e-4)


def test_clustering_script_runs(churn):
    out = run_script({"task": "clustering", "algorithm": "kmeans", "params": {"n_clusters": 3},
                      "preprocessing": [{"type": "drop_columns", "params": {"columns": ["churn"]}}, {"type": "impute", "params": {}},
                                        {"type": "encode", "params": {}}, {"type": "scale", "params": {}}]}, churn, "clu")
    assert "clusters: 3" in out
    assert np.isfinite(float(re.search(r"silhouette: ([\d.]+)", out).group(1)))


EVERY_STEP = [
    {"type": "drop_columns", "params": {"columns": ["age"]}},
    {"type": "filter_rows", "params": {"query": "usage > 0.5"}},
    {"type": "drop_missing", "params": {"axis": "rows"}},
    {"type": "drop_missing", "params": {"axis": "columns", "max_missing_pct": 2}},
    {"type": "fill_forward", "params": {"order_by": "joined", "direction": "interpolate"}},
    {"type": "fill_forward", "params": {"direction": "backward"}},
    {"type": "datetime_features", "params": {"columns": ["joined"], "parts": "all"}},
    {"type": "custom_python", "params": {"code": "def transform(df):\n    df['u3'] = df['usage'] ** 0.5\n    return df"}},
    {"type": "impute", "params": {"strategy": "iterative"}},
    {"type": "impute", "params": {"strategy": "most_frequent", "add_indicator": True}},
    {"type": "log_transform", "params": {}},
    {"type": "normalize", "params": {"norm": "l1", "columns": ["usage"]}},
    {"type": "power_transform", "params": {"method": "yeo-johnson", "columns": ["usage"]}},
    {"type": "text_tfidf", "params": {"columns": ["note"], "max_features": 5}},
    {"type": "select_features", "params": {"method": "variance", "threshold": 0.01}},
    {"type": "select_features", "params": {"method": "correlation"}},
    {"type": "select_features", "params": {"method": "mutual_info", "k": 3}},
    {"type": "select_features", "params": {"method": "tree_importance", "k": 3}},
    {"type": "select_features", "params": {"method": "l1_model", "k": 3}},
    {"type": "select_features", "params": {"method": "rfe", "k": 3}},
    {"type": "clip_outliers", "params": {"method": "percentile", "lower_pct": 5, "upper_pct": 95}},
    {"type": "remove_outliers", "params": {"method": "zscore", "factor": 2.5}},
    {"type": "smote", "params": {"method": "random_under"}},
    {"type": "smote", "params": {"method": "borderline_smote"}},
    {"type": "smote", "params": {"method": "smote_tomek"}},
]


@pytest.mark.parametrize("step", EVERY_STEP, ids=lambda s: f"{s['type']}-{'-'.join(str(v) for v in s.get('params', {}).values())[:30]}")
def test_each_step_script_matches_worker(project, churn, step):
    df = churn.copy()
    rng = np.random.default_rng(5)
    df["joined"] = (np.datetime64("2023-01-01") + rng.integers(0, 700, len(df)).astype("timedelta64[D]")).astype(str)
    df["note"] = rng.choice(["call me back", "happy with plan", "too slow", "price is high"], len(df))
    if step["type"] not in ("datetime_features", "text_tfidf", "fill_forward"):
        df = df.drop(columns=["joined", "note"])
    if step["type"] == "fill_forward":
        df = df.drop(columns=["note"])
    base = [{"type": "impute", "params": {"strategy": "median"}}, {"type": "encode", "params": {"method": "onehot"}}]
    steps = [step, *base] if PREPROCESSING_STAGE[step["type"]] == "rows" else [*base[:1], step, *base[1:]]
    cfg = {"task": "classification", "algorithm": "logistic_regression", "target": "churn", "preprocessing": steps, "seed": 11}
    exp_id = _make(project, df, cfg)
    train.task_handler(exp_id, "t")
    exp = load_experiment(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    out = run_script(cfg, df, f"step-{step['type']}")
    assert metric_of(out, "test", "accuracy") == pytest.approx(exp.metrics["test_accuracy"], abs=1e-4)
    assert metric_of(out, "train", "f1") == pytest.approx(exp.metrics["train_f1"], abs=1e-4)


def test_pipeline_only_script_writes_prepared_splits(churn):
    cfg = {"task": "classification", "target": "churn", "seed": 1,
           "preprocessing": [{"type": "impute", "params": {}}, {"type": "encode", "params": {"method": "onehot"}}, {"type": "smote", "params": {}}]}
    data = _tmp / "prep.csv"
    churn.to_csv(data, index=False)
    script = _tmp / "prep.py"
    script.write_text(classic_script(cfg, model=False))
    res = subprocess.run([sys.executable, str(script), str(data)], capture_output=True, text=True, timeout=120, cwd=_tmp)
    assert res.returncode == 0, res.stderr[-2000:]
    import pandas as pd

    train_df = pd.read_csv(_tmp / "prepared_train.csv")
    assert "plan_basic" in train_df.columns and train_df["churn"].value_counts().nunique() == 1  # balanced by SMOTE
    assert (_tmp / "prepared_test.csv").exists()
