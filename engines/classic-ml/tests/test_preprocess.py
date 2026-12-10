import numpy as np
import pandas as pd
import pytest

from kerniq_classic.preprocess import FeaturePipeline, apply_row_steps, apply_train_row_steps, outlier_bounds

rng = np.random.default_rng(0)
X = pd.DataFrame({"a": np.r_[rng.normal(10, 2, 200), 500.0], "b": rng.exponential(3, 201) + 0.1})


def fit(step):
    return FeaturePipeline([step]).fit(X).transform(X)


@pytest.mark.parametrize("method", ["iqr", "zscore", "percentile"])
def test_cap_outliers_methods(method):
    out = fit({"type": "clip_outliers", "params": {"columns": ["a"], "method": method, "factor": 2}})
    assert out["a"].max() < 100
    low, high = outlier_bounds(X[["a"]], method, 2)
    assert out["a"].max() == pytest.approx(high[0])


@pytest.mark.parametrize("method", ["iqr", "zscore", "percentile"])
def test_remove_outlier_rows(method):
    Xr, _ = apply_train_row_steps(X, None, [{"type": "remove_outliers", "params": {"columns": ["a"], "method": method, "factor": 2}}], "regression", 0)
    assert Xr["a"].max() < 100 and len(Xr) < len(X)


def test_maxabs_and_normalize():
    assert fit({"type": "scale", "params": {"method": "maxabs"}}).abs().max().max() == pytest.approx(1.0)
    out = fit({"type": "normalize", "params": {"norm": "l2"}})
    assert np.allclose(np.sqrt((out ** 2).sum(axis=1)), 1.0)


@pytest.mark.parametrize("method", ["yeo-johnson", "box-cox", "quantile-normal"])
def test_power_transform_reduces_skew(method):
    out = fit({"type": "power_transform", "params": {"columns": ["b"], "method": method}})
    assert abs(out["b"].skew()) < abs(X["b"].skew()) / 2


def test_box_cox_rejects_non_positive():
    with pytest.raises(ValueError, match="strictly positive"):
        FeaturePipeline([{"type": "power_transform", "params": {"columns": ["a"], "method": "box-cox"}}]).fit(X - 20)


def test_normalize_needs_complete_rows():
    with pytest.raises(ValueError, match="missing values"):
        FeaturePipeline([{"type": "normalize", "params": {}}]).fit(X.assign(a=np.nan))


# ---- missing values, encoding, feature engineering, selection, sampling
D = pd.DataFrame({
    "n1": [1.0, np.nan, 3.0, 4.0, np.nan, 6.0, 7.0, 8.0] * 10,
    "n2": np.arange(80, dtype=float),
    "c": ["x", "y", None, "x", "z", "y", "x", "x"] * 10,
    "t": ["red apple", "green apple", "red car", "blue car", "red", "car", "apple pie", "blue sky"] * 10,
    "d": pd.date_range("2024-01-01", periods=80, freq="37h").astype(str),
})
yc = pd.Series([0, 1] * 40)


def pipe(*steps, X=D, y=yc, task="classification"):
    return FeaturePipeline(list(steps), task).fit(X, y)


@pytest.mark.parametrize("strategy", ["constant", "iterative", "knn"])
def test_impute_strategies(strategy):
    out = pipe({"type": "impute", "params": {"columns": ["n1"], "strategy": strategy, "fill_value": "-1", "add_indicator": True}}).transform(D)
    assert out["n1"].isna().sum() == 0 and "missingindicator_n1" in out.columns
    if strategy == "constant":
        assert (out["n1"] == -1).sum() == 20


@pytest.mark.parametrize("method", ["target", "frequency"])
def test_target_and_frequency_encoding(method):
    out = pipe({"type": "encode", "params": {"columns": ["c"], "method": method}}).transform(D)
    assert pd.api.types.is_numeric_dtype(out.filter(like="c").iloc[:, 0])


def test_row_steps_missing_and_dates():
    out = apply_row_steps(D, [{"type": "drop_missing", "params": {"columns": ["n1"]}}])
    assert len(out) == 60
    out = apply_row_steps(D, [{"type": "fill_forward", "params": {"columns": ["n1"], "direction": "interpolate"}}])
    assert out["n1"].isna().sum() == 0
    out = apply_row_steps(D, [{"type": "datetime_features", "params": {"columns": ["d"], "parts": "date+time"}}])
    assert {"d_year", "d_hour", "d_is_weekend"} <= set(out.columns) and "d" not in out.columns


def test_polynomial_binning_tfidf():
    X = D[["n2", "t"]]
    out = pipe({"type": "polynomial", "params": {"columns": ["n2"], "degree": 3}}, {"type": "text_tfidf", "params": {"columns": ["t"]}}, X=X).transform(X)
    assert {"n2", "n2^2", "n2^3"} <= set(out.columns) and any(c.startswith("t__") for c in out.columns)
    b = pipe({"type": "binning", "params": {"columns": ["n2"], "n_bins": 4}}, X=X[["n2"]]).transform(X[["n2"]])
    assert sorted(b["n2"].unique()) == [0, 1, 2, 3]


@pytest.mark.parametrize("method", ["f_test", "mutual_info", "chi2", "variance", "correlation", "l1_model", "tree_importance", "rfe"])
def test_feature_selection_methods(method):
    X = pd.DataFrame({"a": np.arange(80.0), "a2": np.arange(80.0) * 2, "b": yc * 5.0 + 1, "const": 1.0})
    out = pipe({"type": "select_features", "params": {"method": method, "k": 2, "threshold": 0.5 if method == "variance" else 0.0}}, X=X).transform(X)
    assert 1 <= out.shape[1] <= 3
    if method in ("variance", "correlation"):
        assert "const" not in out.columns if method == "variance" else not {"a", "a2"} <= set(out.columns)


@pytest.mark.parametrize("method", ["smote", "borderline_smote", "adasyn", "smote_tomek", "random_over", "random_under", "near_miss"])
def test_balancing_methods(method):
    X = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100)})
    y = pd.Series([1] * 15 + [0] * 85)
    Xr, yr = apply_train_row_steps(X, y, [{"type": "smote", "params": {"method": method}}], "classification", 0)
    counts = yr.value_counts()
    assert counts.max() / counts.min() < 85 / 15 and len(Xr) == len(yr)
