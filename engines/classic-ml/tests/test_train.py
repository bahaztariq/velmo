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


def test_time_split_tests_on_the_latest_rows(project, houses):
    df = houses.assign(day=pd.date_range("2024-01-01", periods=len(houses)).astype(str)).sample(frac=1, random_state=0)
    ds = make_dataset(project, df)
    exp = run(make_experiment(project, ds, "regression", "ridge", target="price", features=["size", "rooms", "city"], preprocessing=STEPS,
                              split={"method": "time", "order_by": "day", "test_size": 0.2, "val_size": 0.1}, cv={"folds": 3}))
    assert exp.status == RunStatus.completed, exp.error
    assert exp.results["split_sizes"] == {"train": 210, "validation": 30, "test": 60}
    assert "cv_neg_root_mean_squared_error_mean" in exp.metrics  # time-ordered folds by default


@pytest.mark.parametrize("strategy", ["kfold", "stratified", "repeated", "group"])
def test_cv_strategies_and_metric(project, churn, strategy):
    df = churn.assign(customer=[f"c{i // 4}" for i in range(len(churn))])
    ds = make_dataset(project, df)
    split = {"method": "group", "group_by": "customer"} if strategy == "group" else {}
    exp = run(make_experiment(project, ds, "classification", "logistic_regression", target="churn", features=["age", "plan", "usage"],
                              preprocessing=STEPS, split=split, cv={"folds": 3, "strategy": strategy, "metric": "balanced_accuracy", "repeats": 2}))
    assert exp.status == RunStatus.completed, exp.error
    assert 0 < exp.metrics["cv_balanced_accuracy_mean"] <= 1
    assert {"mcc", "balanced_accuracy", "cohen_kappa"} <= {k.removeprefix("test_") for k in exp.metrics}


@pytest.mark.parametrize("method", ["grid", "random"])
def test_search_reports_progress_for_each_combination(project, churn, method, monkeypatch):
    from kerniq_api.runtime import Run

    seen = []
    progress = Run.progress
    monkeypatch.setattr(train, "PROGRESS_EVERY_S", 0)
    monkeypatch.setattr(Run, "progress", lambda self, f, m=None: (seen.append((f, m)), progress(self, f, m))[1])
    ds = make_dataset(project, churn)
    exp = run(make_experiment(project, ds, "classification", "decision_tree", target="churn", preprocessing=STEPS,
                              search={"method": method, "space": {"max_depth": [2, 3, 4, 5]}, "n_trials": 4}, cv={"folds": 3}))
    assert exp.status == RunStatus.completed, exp.error
    steps = [(f, m) for f, m in seen if m and "combination" in m and " of 4" in m]
    assert [m.split("combination ")[1] for _, m in steps] == ["1 of 4", "2 of 4", "3 of 4", "4 of 4"]
    assert [f for f, _ in steps] == pytest.approx([0.325, 0.45, 0.575, 0.7])


def test_search_matches_scikit_learn_and_skips_invalid_combinations(project, churn):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    class FakeRun:
        def progress(self, *a): ...
        def log(self, *a): ...

    X, y = churn[["usage"]].fillna(0), (churn["churn"] == "yes").astype(int)
    space = {"penalty": ["l1", "l2"], "C": [0.01, 1.0], "solver": ["lbfgs", "liblinear"]}  # lbfgs can't do l1
    params, info = train.search_params(FakeRun(), "logistic_regression", {}, {"method": "grid", "space": space}, X, y,
                                       "classification", 0, {"folds": 3})
    ref = GridSearchCV(LogisticRegression(max_iter=1000), space, scoring="f1_weighted",
                       cv=StratifiedKFold(3, shuffle=True, random_state=0)).fit(X, y)
    assert info["trials"] == 8
    assert info["best_score"] == pytest.approx(ref.best_score_)
    assert info["best_params"] == ref.best_params_


def test_search_fails_clearly_when_nothing_can_be_trained(project, churn):
    ds = make_dataset(project, churn)
    exp = run(make_experiment(project, ds, "classification", "decision_tree", target="churn", preprocessing=STEPS,
                              search={"method": "grid", "space": {"max_depth": [-1, -2]}}, cv={"folds": 3}))
    assert exp.status == RunStatus.failed
    assert "None of the 2 combinations could be trained" in exp.error


def test_finished_run_is_not_trained_again(project, churn):
    ds = make_dataset(project, churn)
    exp_id = make_experiment(project, ds, "classification", "decision_tree", target="churn", preprocessing=STEPS)
    first = run(exp_id)
    assert first.status == RunStatus.completed, first.error
    again = run(exp_id)  # the queue delivers the same job once more
    assert again.status == RunStatus.completed and again.finished_at == first.finished_at
