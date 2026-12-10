import numpy as np
import pandas as pd
import pytest

from kerniq_classic.preprocess import FeaturePipeline, apply_train_row_steps, outlier_bounds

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
