"""Change column type: what each conversion reads, what it refuses, and that scripts and saved models convert the same way."""

import inspect

import numpy as np
import pandas as pd
import pytest
from test_codegen import metric_of, run_script

from conftest import load_experiment, make_dataset, make_experiment
from kerniq_api.codegen import _row_step
from kerniq_api.column_types import change_type
from kerniq_api.models import RunStatus
from kerniq_classic import train
from kerniq_classic.model import KerniqModel
from kerniq_classic.preprocess import apply_row_steps


def step(to, columns=("c",), **params):
    return {"type": "change_type", "params": {"columns": list(columns), "convert_to": to, **params}}


def convert(values, to, **params):
    df = pd.DataFrame({"c": values})
    out = apply_row_steps(df.copy(), [step(to, **params)])
    scope = {"pd": pd, "df": df.copy()}
    exec(inspect.getsource(change_type) + "\n" + _row_step(step(to, **params)), scope)  # noqa: S102 - generated code under test
    pd.testing.assert_frame_equal(out, scope["df"])
    return out["c"]


@pytest.mark.parametrize("mark,values,expected", [
    ("dot", ["1,200", "950", "$1,234.50", " -3.5 ", "12%", "1 000", "1,20,000", "1e3"], [1200, 950, 1234.5, -3.5, 12, 1000, 120000, 1000]),
    ("comma", ["1.200", "950", "1.234,50 €", "-3,5"], [1200, 950, 1234.5, -3.5]),
])
def test_text_to_number(mark, values, expected):
    assert convert(values, "number", decimal_mark=mark).tolist() == expected


@pytest.mark.parametrize("value", ["1,5", "abc", "12 apples", "inf", "1,234,5", "2024-01-02"])
def test_doubtful_numbers_are_refused_not_guessed(value):
    with pytest.raises(ValueError, match="1 of 2 values can't be read as numbers"):
        convert(["1", value], "number")


def test_blank_values_stay_missing_without_an_error():
    out = convert(["5", "", " ", "N/A", None], "number")
    assert out.iloc[0] == 5 and out.isna().sum() == 4
    assert convert([None, None], "date").isna().all()


def test_unreadable_values_can_become_missing_or_drop_rows():
    assert convert(["1", "x", None], "number", if_invalid="missing").isna().tolist() == [False, True, True]
    assert len(convert(["1", "x", None], "number", if_invalid="drop_rows")) == 2  # blank is not unreadable


def test_number_to_text_ignores_how_the_column_was_stored():
    assert convert([1, 2], "text").tolist() == ["1", "2"]
    assert convert([1.0, np.nan, 2.5], "text").dropna().tolist() == ["1", "2.5"]


@pytest.mark.parametrize("order,pairs", [
    ("month_first", {"12/31/2026": "2026-12-31", "03/04/2026": "2026-03-04", "2026-03-04": "2026-03-04", "2026-03-04 10:30": "2026-03-04 10:30"}),
    ("day_first", {"31/12/2026": "2026-12-31", "03/04/2026": "2026-04-03", "2026-03-04": "2026-03-04", "2026/03/04": "2026-03-04",
                   "4.3.26": "2026-03-04"}),
    ("month_first", {"20260304": "2026-03-04", "2026": "2026-01-01", "1772582400": "2026-03-04", "1772582400000": "2026-03-04",
                     "4 March 2026": "2026-03-04"}),
])
def test_text_to_date(order, pairs):
    assert convert(list(pairs), "date", date_order=order).tolist() == [pd.Timestamp(e) for e in pairs.values()]


@pytest.mark.parametrize("value", ["31/12/2026", "10:30", "12", "May"])
def test_doubtful_dates_are_refused_not_guessed(value):
    with pytest.raises(ValueError, match="can't be read as dates"):
        convert(["01/02/2026", value], "date")


def test_whole_number_dates():
    assert convert([20260304, 20261231], "date").dt.month.tolist() == [3, 12]


def test_true_false():
    assert convert(["Yes", "no", "TRUE", "0", None], "true_false").tolist()[:4] == [1, 0, 1, 0]
    assert convert([True, False], "true_false").tolist() == [1, 0]
    assert convert([True, False], "number").tolist() == [1, 0]
    with pytest.raises(ValueError, match="true or false"):
        convert(["yes", "maybe"], "true_false")


def test_columns_must_be_chosen():
    with pytest.raises(ValueError, match="Choose the columns"):
        apply_row_steps(pd.DataFrame({"c": ["1"]}), [step("number", [])])


def test_saved_model_converts_new_rows_and_keeps_every_row():
    m = KerniqModel("regression", ["c"], [step("number", if_invalid="drop_rows")], None, None, None, "y")
    assert apply_row_steps(pd.DataFrame({"c": ["1,200", "x"]}), m.row_steps)["c"].isna().tolist() == [False, True]


def test_training_script_and_predictions_agree(project, houses):
    import joblib
    from sqlalchemy import select

    from kerniq_api.models import Artifact, ArtifactKind
    from kerniq_api.runtime import session

    rng = np.random.default_rng(0)
    df = houses.copy()
    df["size"] = [f"{v:,.2f}" for v in df["size"] * 100]
    df["sold"] = pd.Series(pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 700, len(df)), unit="D")).dt.strftime("%d/%m/%Y")
    steps = [step("number", ["size"]), step("date", ["sold"], date_order="day_first"), {"type": "datetime_features", "params": {}},
             {"type": "encode", "params": {}}]
    cfg = {"task": "regression", "algorithm": "ridge", "target": "price", "preprocessing": steps, "seed": 3}
    exp_id = make_experiment(project, make_dataset(project, df), "regression", "ridge", target="price", preprocessing=steps, seed=3)
    train.task_handler(exp_id, "t")
    exp = load_experiment(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    assert "size" in exp.results["features_out"] and "sold_month" in exp.results["features_out"]
    out = run_script(cfg, df, "change-type")
    assert metric_of(out, "test", "rmse") == pytest.approx(exp.metrics["test_rmse"], rel=1e-5)

    with session() as db:
        art = db.scalars(select(Artifact).where(Artifact.experiment_id == exp.id, Artifact.kind == ArtifactKind.model)).first()
    raw = df.drop(columns=["price"]).head(20)
    model = joblib.load(art.path)
    together = model.predict(raw)
    alone = [model.predict(raw.iloc[[i]].reset_index(drop=True))[0] for i in range(20)]
    assert together == pytest.approx(alone)
    assert np.corrcoef(together, df["price"].head(20))[0, 1] > 0.9
