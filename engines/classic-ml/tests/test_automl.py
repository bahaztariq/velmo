import joblib
import numpy as np
import pandas as pd

from conftest import load_experiment, make_dataset, make_experiment
from kerniq_api.models import RunStatus
from kerniq_classic import automl, train


def messy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.exponential(size=n) * 10
    plan = rng.choice(["basic", "pro", "team"], size=n)
    y = np.where(x1 + (plan == "pro") * 1.5 + rng.normal(scale=0.5, size=n) > 0.5, "yes", "no")
    df = pd.DataFrame({"x1": x1, "x2": x2, "plan": plan, "user_id": [f"u{i}" for i in range(n)], "churn": y})
    df.loc[rng.choice(n, 30, replace=False), "x1"] = np.nan
    df.loc[rng.choice(n, 20, replace=False), "plan"] = None
    return df


def test_recommend_explains_each_step():
    steps, why = automl.recommend(messy(), ["x1", "x2", "plan", "user_id"], "classification")
    kinds = [s["type"] for s in steps]
    assert kinds[0] == "drop_columns" and steps[0]["params"]["columns"] == ["user_id"]
    assert {"impute", "encode", "scale"} <= set(kinds) and len(why) == len(steps)


def test_automl_picks_by_cv_and_scores_test_once(project):
    ds = make_dataset(project, messy(), name="messy")
    exp_id = make_experiment(project, ds, "classification", "automl", target="churn",
                             automl={"algorithms": ["logistic_regression", "random_forest", "knn"]}, cv={"folds": 3})
    train.task_handler(exp_id, "t")
    exp = load_experiment(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    a = exp.results["automl"]
    board = [b for b in a["leaderboard"] if b["status"] == "ok"]
    assert [b["rank"] for b in board] == [1, 2, 3] and board[0]["algorithm"] == a["best"]
    assert board[0]["mean"] >= board[-1]["mean"] and len(board[0]["folds"]) == 3
    assert "test_accuracy" in exp.metrics  # only the winner is scored on the test split
    assert any(s["type"] == "drop_columns" for s in a["preprocessing"]) and a["preprocessing_reasons"]
    from kerniq_api.models import Artifact
    from kerniq_api.runtime import session

    with session() as s:
        path = s.query(Artifact).filter(Artifact.experiment_id == exp.id).first().path
    model = joblib.load(path)
    pred = model.predict(pd.DataFrame([{"x1": 1.0, "x2": 3.0, "plan": "pro", "user_id": "new"}]))
    assert pred[0] in ("yes", "no")


def test_folds_never_see_the_test_rows(project, monkeypatch):
    """Every row AutoML scores during selection comes from the training split."""
    df = messy(300, seed=1)
    df["row"] = np.arange(len(df))
    seen = []
    real = automl.select

    def spy(run, cfg, X, y, *a, **k):
        seen.extend(X["row"].tolist())
        return real(run, cfg, X, y, *a, **k)

    monkeypatch.setattr(automl, "select", spy)
    ds = make_dataset(project, df, name="rows")
    exp_id = make_experiment(project, ds, "classification", "automl", target="churn", automl={"algorithms": ["logistic_regression"]},
                             split={"test_size": 0.2, "val_size": 0.1})
    train.task_handler(exp_id, "t")
    exp = load_experiment(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    assert len(seen) == exp.results["split_sizes"]["train"] and len(set(seen)) == len(seen)


def test_regression_automl(project):
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    df["y"] = 3 * df.a - df.b + rng.normal(scale=0.1, size=300)
    ds = make_dataset(project, df, name="reg")
    exp_id = make_experiment(project, ds, "regression", "automl", target="y", automl={"algorithms": ["ridge", "random_forest_regressor"]})
    train.task_handler(exp_id, "t")
    exp = load_experiment(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    assert exp.results["automl"]["best"] == "ridge" and exp.metrics["test_r2"] > 0.95
