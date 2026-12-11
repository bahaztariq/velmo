"""Join, group, pivot, unpivot, text cleaning and lag features: engine behaviour and the generated script agree."""

import numpy as np
import pandas as pd
import pytest

from kerniq_api.codegen import _row_step
from kerniq_classic.model import KerniqModel
from kerniq_classic.preprocess import apply_row_steps


def _script(df: pd.DataFrame, step: dict, other: pd.DataFrame | None = None) -> pd.DataFrame:
    scope = {"pd": pd, "np": np, "df": df.copy()}
    code = _row_step(step)
    if other is not None:
        code = code.replace("pd.read_csv(", "(lambda _n: OTHER)(")
        scope["OTHER"] = other
    exec(code, scope)  # noqa: S102 - generated code under test
    return scope["df"]


def _same(step, df, other=None, tables=None):
    a = apply_row_steps(df.copy(), [step], tables)
    b = _script(df, step, other)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_dtype=False)
    return a


ORDERS = pd.DataFrame({"order_id": range(8), "customer": ["a", "b", "a", "c", "b", "a", "c", "d"],
                       "amount": [10.0, 5, 7, 3, 8, 1, 2, 4], "day": pd.date_range("2026-01-01", periods=8)})
CUSTOMERS = pd.DataFrame({"cid": ["a", "b", "c", "c"], "segment": ["gold", "silver", "bronze", "dup"]})


def test_join_left_keeps_rows_and_matches_script():
    step = {"type": "join", "params": {"dataset": "x", "left_on": "customer", "right_on": "cid", "how": "left"}}
    out = _same(step, ORDERS, CUSTOMERS, {"x": CUSTOMERS})
    assert len(out) == len(ORDERS)
    assert "cid" not in out.columns
    assert out.loc[out.customer == "c", "segment"].unique().tolist() == ["bronze"]  # first match kept
    assert out.loc[out.customer == "d", "segment"].isna().all()


def test_join_errors_are_plain():
    with pytest.raises(ValueError, match="Choose the dataset"):
        apply_row_steps(ORDERS.copy(), [{"type": "join", "params": {"dataset": "x", "left_on": "customer"}}], {})
    with pytest.raises(ValueError, match="isn't in this dataset"):
        apply_row_steps(ORDERS.copy(), [{"type": "join", "params": {"dataset": "x", "left_on": "nope"}}], {"x": CUSTOMERS})


def test_group_aggregate():
    step = {"type": "group_aggregate", "params": {"group_by": ["customer"], "aggregations": "amount:sum, amount:mean, order_id:count"}}
    out = _same(step, ORDERS)
    assert out.columns.tolist() == ["customer", "amount_sum", "amount_mean", "order_id_count"]
    assert out.set_index("customer").loc["a", "amount_sum"] == 18
    with pytest.raises(ValueError, match="column:function"):
        apply_row_steps(ORDERS.copy(), [{"type": "group_aggregate", "params": {"group_by": ["customer"], "aggregations": "amount:avg"}}])


def test_pivot_and_unpivot_round_trip():
    long = pd.DataFrame({"store": [1, 1, 2, 2], "month": ["jan", "feb", "jan", "feb"], "sales": [3.0, 4, 5, 6]})
    wide = _same({"type": "pivot", "params": {"index": ["store"], "columns_from": "month", "values": "sales", "aggfunc": "sum"}}, long)
    assert set(wide.columns) == {"store", "sales_feb", "sales_jan"}
    back = _same({"type": "unpivot", "params": {"id_columns": ["store"], "value_columns": ["sales_jan", "sales_feb"],
                                                "var_name": "month", "value_name": "sales"}}, wide)
    assert len(back) == 4 and back.sales.sum() == 18


def test_text_clean():
    df = pd.DataFrame({"t": ["  Hello, World!! 42 ", "Visit https://x.io NOW"], "n": [1, 2]})
    step = {"type": "text_clean", "params": {"columns": ["t"], "remove_punctuation": True, "remove_digits": True,
                                             "pattern": r"https?://\S+", "replacement": ""}}
    out = _same(step, df)
    assert out.t.tolist() == ["hello world", "visit now"]
    with pytest.raises(ValueError, match="regular expression"):
        apply_row_steps(df.copy(), [{"type": "text_clean", "params": {"pattern": "("}}])


@pytest.mark.parametrize("group", ["", "customer"])
def test_lag_features_only_look_back(group):
    step = {"type": "lag_features", "params": {"columns": ["amount"], "order_by": "day", "group_by": group,
                                               "lags": "1,2", "windows": "2", "stats": "mean+std"}}
    out = _same(step, ORDERS.sample(frac=1, random_state=0))
    first = out.iloc[0] if not group else out[out.customer == "a"].iloc[0]
    assert np.isnan(first["amount_lag1"]) and np.isnan(first["amount_roll2_mean"])  # nothing before the first row
    if not group:
        assert out.amount_lag1.iloc[1] == out.amount.iloc[0]
        assert out.amount_roll2_mean.iloc[2] == pytest.approx(out.amount.iloc[:2].mean())
    else:
        a = out[out.customer == "a"]
        assert a.amount_lag1.iloc[1] == a.amount.iloc[0]
        assert a.amount_roll2_mean.iloc[2] == pytest.approx(a.amount.iloc[:2].mean())


def test_saved_model_keeps_joined_table(tmp_path):
    path = tmp_path / "customers.csv"
    CUSTOMERS.to_csv(path, index=False)
    step = {"type": "join", "params": {"dataset": "x", "left_on": "customer", "right_on": "cid", "_path": str(path), "_format": "csv"}}
    m = KerniqModel("classification", ["segment"], [step], None, None, None, "y")
    path.unlink()  # the model must not need the file any more
    out = apply_row_steps(pd.DataFrame({"customer": ["b"]}), m.row_steps, m.tables)
    assert out.segment.tolist() == ["silver"]
