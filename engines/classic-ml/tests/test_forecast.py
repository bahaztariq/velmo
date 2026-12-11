"""Forecasting: series preparation, every model on a holdout, intervals, and the saved forecaster."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from conftest import load_experiment, make_dataset, make_experiment
from kerniq_api.models import Artifact, RunStatus
from kerniq_api.runtime import session
from kerniq_classic import forecast, train
from kerniq_classic.worker import predict


@pytest.fixture
def sales():
    """Eight years of monthly sales: trend, a yearly season and noise, as several rows per month."""
    rng = np.random.default_rng(0)
    months = pd.date_range("2017-01-01", periods=96, freq="MS")
    level = 100 + np.arange(96) * 1.5 + 20 * np.sin(2 * np.pi * np.arange(96) / 12)
    rows = []
    for m, v in zip(months, level, strict=True):
        for part in (0.4, 0.6):  # two orders a month that add up to the monthly value
            rows.append({"order_date": (m + pd.Timedelta(days=int(rng.integers(0, 27)))).date().isoformat(),
                         "amount": v * part + rng.normal(0, 2), "store": "a"})
    return pd.DataFrame(rows)


def test_prepare_series_sums_per_month_and_fills_gaps(sales):
    gappy = sales[~sales["order_date"].str.startswith("2019-05")]
    y, freq, filled = forecast.prepare_series(gappy, "order_date", "amount")
    assert freq == "MS" and len(y) == 96 and filled == 1
    may, apr, jun = y[pd.Timestamp("2019-05-01")], y[pd.Timestamp("2019-04-01")], y[pd.Timestamp("2019-06-01")]
    assert min(apr, jun) <= may <= max(apr, jun)  # interpolated, not a fake zero


def test_infer_freq_daily_and_weekly():
    assert forecast.infer_freq(pd.date_range("2024-01-01", periods=30, freq="D")) == "D"
    assert forecast.infer_freq(pd.date_range("2024-01-01", periods=30, freq="W-SUN")) == "W"
    assert forecast.infer_freq(pd.date_range("2024-01-01", periods=30, freq="h")) == "h"


@pytest.mark.parametrize("algorithm", ["seasonal_naive", "ets", "arima", "lag_gbm"])
def test_models_score_on_the_holdout_and_forecast_ahead(sales, algorithm):
    params = {"P": 1, "D": 1} if algorithm == "arima" else {}
    metrics, results, bundle = forecast.run_forecast(sales, {"target": "amount", "forecast": {"date_column": "order_date", "horizon": 12}},
                                                     algorithm, params, 42)
    f = results["forecast"]
    assert f["frequency"] == "MS" and f["season_length"] == 12 and len(f["holdout"]["predicted"]) == 12
    assert metrics["test_mae"] > 0 and "baseline_mae" in metrics and "test_mase" in metrics
    lo, hi, mid = map(np.asarray, (f["holdout"]["lower"], f["holdout"]["upper"], f["holdout"]["predicted"]))
    assert np.all(lo <= mid) and np.all(mid <= hi)
    assert 0 <= metrics["test_interval_coverage"] <= 1
    assert f["future"][0]["date"].startswith("2025-01-01") and len(f["future"]) == 12
    if algorithm != "seasonal_naive":  # the series has a trend, so real models should beat repeating last year
        assert metrics["test_mae"] < metrics["baseline_mae"] * 1.5


def test_holdout_values_do_not_reach_the_model(sales):
    """Changing the held-out months must not change the holdout forecast."""
    cfg = {"target": "amount", "forecast": {"date_column": "order_date", "horizon": 12}}
    _, a, _ = forecast.run_forecast(sales, cfg, "ets", {}, 42)
    later = sales.copy()
    later.loc[later["order_date"] >= "2024-01-01", "amount"] *= 10
    _, b, _ = forecast.run_forecast(later, cfg, "ets", {}, 42)
    assert np.allclose(a["forecast"]["holdout"]["predicted"], b["forecast"]["holdout"]["predicted"])


def test_too_short_a_series_is_refused(sales):
    with pytest.raises(ValueError, match="needs at least"):
        cfg = {"target": "amount", "forecast": {"date_column": "order_date", "horizon": 12, "frequency": "MS"}}
        forecast.run_forecast(sales.head(40), cfg, "ets", {}, 42)


def test_training_run_saves_a_forecaster(project, sales):
    ds = make_dataset(project, sales, "sales")
    exp_id = make_experiment(project, ds, "forecasting", "ets", target="amount",
                             forecast={"date_column": "order_date", "horizon": 6, "interval": 0.8})
    train.task_handler(exp_id, "t1")
    exp = load_experiment(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    assert exp.results["forecast"]["interval"] == 0.8
    with session() as s:
        art = s.scalar(select(Artifact).where(Artifact.experiment_id == exp.id))
    assert art.meta["task"] == "forecasting"
    out = predict(art.path, [{"horizon": 3}])
    assert [r["date"][:10] for r in out["predictions"]] == ["2025-01-01", "2025-02-01", "2025-03-01"]
    assert all(r["lower"] <= r["forecast"] <= r["upper"] for r in out["predictions"])
    assert joblib.load(art.path).forecast(1)[0]["forecast"] == out["predictions"][0]["forecast"]


@pytest.mark.parametrize("algorithm", ["seasonal_naive", "ets", "arima", "lag_gbm"])
def test_generated_script_gives_the_same_forecast(sales, algorithm, tmp_path):
    import subprocess
    import sys

    from kerniq_api.codegen import classic_script

    cfg = {"task": "forecasting", "algorithm": algorithm, "target": "amount", "seed": 42,
           "params": {"P": 1, "D": 1} if algorithm == "arima" else {},
           "forecast": {"date_column": "order_date", "horizon": 6, "interval": 0.8}}
    _, results, _ = forecast.run_forecast(sales, cfg, algorithm, cfg["params"], 42)
    sales.to_csv(tmp_path / "data.csv", index=False)
    (tmp_path / "run.py").write_text(classic_script(cfg, "data.csv"))
    subprocess.run([sys.executable, "run.py"], cwd=tmp_path, check=True, capture_output=True, timeout=300)
    out = pd.read_csv(tmp_path / "forecast.csv")
    engine = pd.DataFrame(results["forecast"]["future"])
    assert np.allclose(out["forecast"], engine["forecast"], rtol=1e-6)
    assert np.allclose(out["lower"], engine["lower"], rtol=1e-6, equal_nan=True)
