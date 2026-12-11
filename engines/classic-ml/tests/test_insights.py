"""Explanations, partial dependence, calibration, threshold tuning and ensembles."""

import joblib
import numpy as np
import pytest
from sqlalchemy import select
from test_train import STEPS

from conftest import load_experiment, make_dataset, make_experiment
from kerniq_api.codegen import classic_script
from kerniq_api.models import Artifact, RunStatus
from kerniq_api.runtime import session
from kerniq_classic import insights, train


def run(exp_id):
    train.task_handler(exp_id, "t1")
    return load_experiment(exp_id)


def _model(exp):
    with session() as s:
        return joblib.load(s.scalar(select(Artifact).where(Artifact.experiment_id == exp.id)).path)


@pytest.mark.parametrize("algorithm", ["random_forest", "logistic_regression", "xgboost"])
def test_explanations_and_partial_dependence(project, churn, algorithm):
    ds = make_dataset(project, churn)
    exp = run(make_experiment(project, ds, "classification", algorithm, target="churn", preprocessing=STEPS))
    assert exp.status == RunStatus.completed, exp.error
    ex = exp.results["explanations"]
    assert ex["global"] and ex["beeswarm"] and ex["output"] == "yes"
    assert ex["method"] == ("permutation" if algorithm == "logistic_regression" else "tree")
    assert exp.results["partial_dependence"][0]["lines"]
    assert 0 <= exp.results["calibration"]["brier"] <= 1
    rows = insights.explain_rows(_model(exp), churn.head(3))
    assert len(rows) == 3 and rows[0]["contributions"]


def test_regression_explanations(project, houses):
    ds = make_dataset(project, houses)
    exp = run(make_experiment(project, ds, "regression", "random_forest_regressor", target="price"))
    assert exp.status == RunStatus.completed, exp.error
    assert exp.results["explanations"]["global"][0]["mean_abs_shap"] > 0
    assert exp.results["partial_dependence"][0]["lines"]["prediction"]


def test_calibration_and_threshold(project, churn):
    ds = make_dataset(project, churn)
    exp = run(make_experiment(project, ds, "classification", "random_forest", target="churn", preprocessing=STEPS,
                              calibration={"method": "isotonic"}, threshold={"metric": "f1"}))
    assert exp.status == RunStatus.completed, exp.error
    cal, thr = exp.results["calibration"], exp.results["threshold"]
    assert cal["method"] == "isotonic" and "brier_validation_after" in cal
    assert 0 < thr["best"] < 1 and thr["best_score"] >= thr["score_at_0_5"] and thr["chosen_on"] == "validation rows"
    m = _model(exp)
    assert m.estimator.threshold == thr["best"]
    assert set(m.predict(churn.head(20))) <= {"yes", "no"}


def test_threshold_needs_two_classes(project):
    import pandas as pd

    rng = np.random.default_rng(0)
    three = pd.DataFrame({"a": rng.normal(size=150), "b": rng.normal(size=150), "species": ["x", "y", "z"] * 50})
    ds = make_dataset(project, three)
    exp = run(make_experiment(project, ds, "classification", "logistic_regression", target="species", threshold={"metric": "f1"}))
    assert exp.status == RunStatus.failed and "two classes" in exp.error


def test_best_threshold_prefers_better_cutoff():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.1).astype(int)
    p = np.clip(0.25 * y + rng.random(2000) * 0.4, 0, 1)  # positives never reach 0.5
    t, info = insights.best_threshold(y, p, "f1")
    assert t < 0.5 and info["best_score"] > info["score_at_0_5"]


@pytest.mark.parametrize("algorithm,params", [
    ("voting_classifier", {"estimators": ["logistic_regression", "random_forest", "knn"], "voting": "soft"}),
    ("stacking_classifier", {"estimators": ["random_forest", "hist_gradient_boosting"], "final_estimator": "logistic_regression", "cv": 3}),
])
def test_ensembles(project, churn, algorithm, params):
    ds = make_dataset(project, churn)
    exp = run(make_experiment(project, ds, "classification", algorithm, target="churn", preprocessing=STEPS, params=params,
                              explain={"enabled": False}))
    assert exp.status == RunStatus.completed, exp.error
    assert exp.metrics["test_accuracy"] > 0.5
    code = classic_script({**exp.config, "task": "classification", "algorithm": algorithm}, "data.csv")
    compile(code, "train.py", "exec")
    assert "from sklearn.neighbors import KNeighborsClassifier" in code or "HistGradientBoostingClassifier" in code


def test_regression_ensemble(project, houses):
    ds = make_dataset(project, houses)
    exp = run(make_experiment(project, ds, "regression", "stacking_regressor", target="price",
                              params={"estimators": ["ridge", "random_forest_regressor"], "cv": 3}, explain={"enabled": False}))
    assert exp.status == RunStatus.completed, exp.error


def test_ensemble_needs_two_members(project, churn):
    ds = make_dataset(project, churn)
    exp = run(make_experiment(project, ds, "classification", "voting_classifier", target="churn", preprocessing=STEPS,
                              params={"estimators": ["random_forest"]}))
    assert exp.status == RunStatus.failed and "at least two" in exp.error


def test_batch_prediction_file_and_row_explanations(project, churn, tmp_path):
    import pandas as pd

    from kerniq_classic import worker

    ds = make_dataset(project, churn)
    exp = run(make_experiment(project, ds, "classification", "random_forest", target="churn", preprocessing=STEPS))
    with session() as s:
        path = s.scalar(select(Artifact).where(Artifact.experiment_id == exp.id)).path
    src = tmp_path / "new.csv"
    churn.drop(columns=["churn"]).head(130).to_csv(src, index=False)
    out = tmp_path / "pred.parquet"
    assert worker.predict_file(path, str(src), "csv", str(out), chunk=50) == {"rows": 130}
    got = pd.read_parquet(out)
    assert len(got) == 130 and set(got.prediction) <= {"yes", "no"}
    assert np.allclose(got["probability_yes"] + got["probability_no"], 1)
    res = worker.predict(path, churn.head(2).to_dict("records"), True)
    assert len(res["explanations"]) == 2 and res["explanations"][0]["contributions"][0]["feature"]
