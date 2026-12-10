import joblib
import pandas as pd
import pytest

from conftest import load_experiment, make_dataset, make_experiment
from kerniq_api.models import RunStatus
from kerniq_classic import train


def run(exp_id):
    train.task_handler(exp_id, "t1")
    return load_experiment(exp_id)


STEPS = [
    {"type": "impute", "params": {"strategy": "median"}},
    {"type": "encode", "params": {"method": "onehot"}},
    {"type": "scale", "params": {"method": "standard"}},
]


@pytest.mark.parametrize("algorithm", ["logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost",
                                       "knn", "naive_bayes", "decision_tree", "svm", "gradient_boosting"])
def test_classification_algorithms(project, churn, algorithm):
    ds = make_dataset(project, churn)
    exp = run(make_experiment(project, ds, "classification", algorithm, target="churn", preprocessing=STEPS,
                              params={"probability": True} if algorithm == "svm" else {}))
    assert exp.status == RunStatus.completed, exp.error
    assert 0.5 < exp.metrics["test_accuracy"] <= 1.0
    assert exp.results["confusion_matrix"]["labels"] == ["no", "yes"]
    assert sum(exp.results["split_sizes"].values()) == len(churn)


def test_classification_saves_usable_model(project, churn):
    from sqlalchemy import select

    from kerniq_api.models import Artifact
    from kerniq_api.runtime import session

    ds = make_dataset(project, churn)
    exp = run(make_experiment(project, ds, "classification", "random_forest", target="churn", preprocessing=STEPS,
                              cv={"folds": 3}))
    assert exp.status == RunStatus.completed, exp.error
    assert "cv_f1_weighted_mean" in exp.metrics
    assert "roc_curve" in exp.results and exp.results["feature_importance"]
    with session() as s:
        art = s.scalar(select(Artifact).where(Artifact.experiment_id == exp.id))
    model = joblib.load(art.path)
    preds = model.predict(pd.DataFrame([{"age": 30, "plan": "basic", "usage": 1.0},
                                        {"age": None, "plan": "unseen-plan", "usage": 20.0}]))
    assert set(preds) <= {"yes", "no"}
    assert set(model.predict_proba(churn.head(2))[0]) == {"yes", "no"}


def test_no_leakage_scaler_fit_on_train_only(project, houses):
    ds = make_dataset(project, houses)
    exp = run(make_experiment(project, ds, "regression", "ridge", target="price",
                              preprocessing=[{"type": "scale", "params": {"method": "standard"}}],
                              split={"test_size": 0.25, "val_size": 0.0}))
    assert exp.status == RunStatus.completed, exp.error
    from sqlalchemy import select

    from kerniq_api.models import Artifact
    from kerniq_api.runtime import session

    with session() as s:
        art = s.scalar(select(Artifact).where(Artifact.experiment_id == exp.id))
    bundle = joblib.load(art.path)
    scaler = next(est for kind, cols, est in bundle.preprocessor.fitted_ if hasattr(est, "mean_"))
    assert scaler.n_samples_seen_ == exp.results["split_sizes"]["train"] < len(houses)


@pytest.mark.parametrize("algorithm", ["linear_regression", "random_forest_regressor", "xgboost_regressor", "lasso"])
def test_regression(project, houses, algorithm):
    ds = make_dataset(project, houses)
    exp = run(make_experiment(project, ds, "regression", algorithm, target="price", preprocessing=STEPS))
    assert exp.status == RunStatus.completed, exp.error
    assert exp.metrics["test_r2"] > 0.8
    assert len(exp.results["residuals"]) == exp.results["split_sizes"]["test"]


@pytest.mark.parametrize("method", ["grid", "random", "bayesian"])
def test_search(project, churn, method):
    ds = make_dataset(project, churn)
    space = {"max_depth": {"min": 2, "max": 8}, "n_estimators": [20, 50]}
    exp = run(make_experiment(project, ds, "classification", "random_forest", target="churn", preprocessing=STEPS,
                              search={"method": method, "space": space, "n_trials": 4}, cv={"folds": 3}))
    assert exp.status == RunStatus.completed, exp.error
    assert exp.results["search"]["trials"] >= 4
    assert set(exp.results["search"]["best_params"]) <= {"max_depth", "n_estimators"}


@pytest.mark.parametrize("task,algorithm", [("clustering", "kmeans"), ("clustering", "dbscan"),
                                            ("dimensionality_reduction", "pca"),
                                            ("anomaly_detection", "isolation_forest")])
def test_unsupervised(project, houses, task, algorithm):
    ds = make_dataset(project, houses)
    exp = run(make_experiment(project, ds, task, algorithm, preprocessing=STEPS))
    assert exp.status == RunStatus.completed, exp.error
    assert exp.results["projection"]["x"]


def test_smote_only_touches_training_rows(project, churn):
    ds = make_dataset(project, churn)
    exp = run(make_experiment(project, ds, "classification", "logistic_regression", target="churn",
                              preprocessing=STEPS + [{"type": "smote", "params": {}}]))
    assert exp.status == RunStatus.completed, exp.error
    sizes = exp.results["split_sizes"]
    assert sizes["test"] == round(len(churn) * 0.2)


def test_failure_is_recorded_not_faked(project, churn):
    ds = make_dataset(project, churn)
    exp = run(make_experiment(project, ds, "classification", "random_forest", target="missing_column"))
    assert exp.status == RunStatus.failed
    assert "missing_column" in exp.error
    assert exp.metrics == {}


def test_cancelled_before_start(project, churn):
    from kerniq_api.models import Experiment
    from kerniq_api.runtime import session

    ds = make_dataset(project, churn)
    exp_id = make_experiment(project, ds, "classification", "random_forest", target="churn")
    import uuid
    with session() as s:
        s.get(Experiment, uuid.UUID(exp_id)).status = RunStatus.cancelled
        s.commit()
    exp = run(exp_id)
    assert exp.status == RunStatus.cancelled
