"""Time-series forecasting: one target over a date column, a holdout of the last periods, and intervals.

Every model is scored on the same holdout against a seasonal naive baseline, so a fancy model that
doesn't beat "same as last season" is easy to spot.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

# Pandas offset alias -> (label, default season length)
FREQS = {"h": ("hourly", 24), "D": ("daily", 7), "W": ("weekly", 52), "MS": ("monthly", 12), "QS": ("quarterly", 4), "YS": ("yearly", 1)}


def infer_freq(idx: pd.DatetimeIndex) -> str:
    """The calendar step between rows, rounded to the nearest common one."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        guess = pd.infer_freq(idx) if len(idx) >= 3 else None
    guess = getattr(guess, "freqstr", guess)
    if guess:
        g = guess.upper()
        for alias in ("MS", "QS", "YS"):
            if g.startswith(alias[0]) and not g.startswith("MIN"):
                return alias
        if g.startswith("W"):
            return "W"
        if g in ("D", "B"):
            return "D"
        if g in ("H", "h") or g.endswith("H"):
            return "h"
    step = pd.Series(idx).diff().median()
    days = step / pd.Timedelta(days=1)
    for alias, d in (("h", 1 / 24), ("D", 1), ("W", 7), ("MS", 30.4), ("QS", 91.3), ("YS", 365.25)):
        if days <= d * 1.5:
            return alias
    return "YS"


def prepare_series(df: pd.DataFrame, date_col: str, target: str, freq: str | None = None, agg: str = "sum") -> tuple[pd.Series, str, int]:
    """Aggregate rows to one value per period and fill missing periods. Returns (series, freq, filled)."""
    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' isn't in the data")
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' isn't in the data")
    dates = pd.to_datetime(df[date_col], errors="coerce", utc=True).dt.tz_localize(None)
    y = pd.to_numeric(df[target], errors="coerce")
    ok = dates.notna() & y.notna()
    if ok.sum() < 10:
        raise ValueError(f"Only {int(ok.sum())} rows have both a date and a number in '{target}'; need at least 10")
    s = pd.Series(y[ok].to_numpy(dtype=float), index=pd.DatetimeIndex(dates[ok]))
    freq = freq or infer_freq(s.index.sort_values().unique())
    if freq not in FREQS:
        raise ValueError(f"Frequency must be one of {', '.join(FREQS)}")
    if agg not in ("sum", "mean", "last"):
        raise ValueError("Aggregation must be sum, mean or last")
    s = s.resample(freq).agg(agg)
    if agg == "sum":  # resample sums empty periods to 0; mark them missing so they're interpolated, not faked as zero
        counts = pd.Series(1, index=pd.DatetimeIndex(dates[ok])).resample(freq).sum()
        s[counts == 0] = np.nan
    filled = int(s.isna().sum())
    s = s.interpolate(method="time").bfill().ffill()
    return s.astype(float), freq, filled


# ------------------------------------------------------------------ models

def _z(level: float) -> float:
    return float(stats.norm.ppf(0.5 + level / 2))


class SeasonalNaive:
    """Repeats the last season. Intervals widen with each season ahead (Hyndman and Athanasopoulos, 5.5)."""

    def __init__(self, season_length: int = 1, **_):
        self.m = max(1, int(season_length))

    def fit(self, y: pd.Series):
        m = self.m if len(y) > self.m else 1
        self.m_used, self.last = m, y.to_numpy()[-m:]
        resid = y.to_numpy()[m:] - y.to_numpy()[:-m]
        self.sd = float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.0
        return self

    def forecast(self, h: int, level: float):
        k = np.arange(h)
        mean = self.last[k % self.m_used]
        half = _z(level) * self.sd * np.sqrt(k // self.m_used + 1)
        return mean, mean - half, mean + half


class ETS:
    """Exponential smoothing state space model (statsmodels ETSModel), with model-based intervals."""

    def __init__(self, trend: str = "add", damped: bool = True, seasonal: str = "add", season_length: int = 1, **_):
        self.trend = None if trend in (None, "none") else trend
        self.damped = bool(damped) and self.trend is not None
        self.seasonal = None if seasonal in (None, "none") else seasonal
        self.m = int(season_length)

    def fit(self, y: pd.Series):
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel

        seasonal = self.seasonal if self.m > 1 and len(y) >= 2 * self.m + 2 else None
        if (seasonal == "mul" or self.trend == "mul") and (y <= 0).any():
            raise ValueError("Multiplicative trend or season needs every value above zero")
        self.used = {"trend": self.trend, "damped": self.damped, "seasonal": seasonal}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = ETSModel(y.reset_index(drop=True), error="add", trend=self.trend, damped_trend=self.damped,
                                seasonal=seasonal, seasonal_periods=self.m if seasonal else None).fit(disp=False)
        return self

    def forecast(self, h: int, level: float):
        n = self.res.nobs
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pr = self.res.get_prediction(start=n, end=n + h - 1).summary_frame(alpha=1 - level)
        return pr["mean"].to_numpy(), pr["pi_lower"].to_numpy(), pr["pi_upper"].to_numpy()


class ARIMA:
    """(Seasonal) ARIMA from statsmodels, with model-based intervals."""

    def __init__(self, p: int = 1, d: int = 1, q: int = 1, P: int = 0, D: int = 0, Q: int = 0, season_length: int = 1, **_):
        self.order = (int(p), int(d), int(q))
        self.seasonal_order = (int(P), int(D), int(Q), int(season_length)) if season_length > 1 and (P or D or Q) else (0, 0, 0, 0)

    def fit(self, y: pd.Series):
        from statsmodels.tsa.arima.model import ARIMA as _ARIMA

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = _ARIMA(y.reset_index(drop=True), order=self.order, seasonal_order=self.seasonal_order).fit()
        return self

    def forecast(self, h: int, level: float):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = self.res.get_forecast(h)
            ci = np.asarray(f.conf_int(alpha=1 - level))
        return np.asarray(f.predicted_mean), ci[:, 0], ci[:, 1]


class LagGBM:
    """Gradient boosting on past values (lags, a seasonal lag, rolling mean) and calendar fields, forecast step by step.

    Intervals come from the model's own multi-step errors on the last part of the training series
    (fitted on the part before it), so they are empirical rather than from a formula.
    """

    def __init__(self, lags: int = 12, season_length: int = 1, max_iter: int = 300, learning_rate: float = 0.05, seed: int = 42, **_):
        self.lags, self.m = max(1, int(lags)), int(season_length)
        self.max_iter, self.lr, self.seed = int(max_iter), float(learning_rate), seed

    def _features(self, hist: np.ndarray, when: pd.Timestamp) -> list[float]:
        row = [hist[-k] for k in range(1, self.lags + 1)]
        row.append(hist[-self.m] if self.m > 1 and len(hist) >= self.m else hist[-1])
        row.append(float(np.mean(hist[-min(len(hist), max(self.m, 3)):])))
        return [*row, when.month, when.day_of_week, when.hour, when.day_of_year]

    def _fit_model(self, y: pd.Series):
        from sklearn.ensemble import HistGradientBoostingRegressor

        v, start = y.to_numpy(), max(self.lags, self.m)
        if len(v) - start < 8:
            raise ValueError(f"Lag model needs at least {start + 8} periods; lower the number of lags")
        X = [self._features(v[:t], y.index[t]) for t in range(start, len(v))]
        return HistGradientBoostingRegressor(max_iter=self.max_iter, learning_rate=self.lr, random_state=self.seed).fit(X, v[start:])

    def _recursive(self, model, y: pd.Series, h: int, freq: str) -> np.ndarray:
        hist = list(y.to_numpy())
        dates = pd.date_range(y.index[-1], periods=h + 1, freq=freq)[1:]
        out = []
        for d in dates:
            p = float(model.predict([self._features(np.asarray(hist), d)])[0])
            out.append(p)
            hist.append(p)
        return np.asarray(out)

    def fit(self, y: pd.Series):
        self.y, self.freq = y, y.index.freqstr or infer_freq(y.index)
        self.model = self._fit_model(y)
        self.err = None
        cal = max(4, len(y) // 5)
        try:
            inner = self._fit_model(y.iloc[:-cal])
            self.err = np.abs(self._recursive(inner, y.iloc[:-cal], cal, self.freq) - y.to_numpy()[-cal:])
        except ValueError:
            pass
        return self

    def forecast(self, h: int, level: float):
        mean = self._recursive(self.model, self.y, h, self.freq)
        if self.err is None or not len(self.err):
            return mean, mean * np.nan, mean * np.nan
        # Error at step k is taken from the calibration errors up to that step (the last one beyond them).
        half = np.array([np.quantile(self.err[:min(k + 1, len(self.err))], level) for k in range(h)])
        return mean, mean - half, mean + half


MODELS = {"seasonal_naive": SeasonalNaive, "ets": ETS, "arima": ARIMA, "lag_gbm": LagGBM}


def build(algorithm: str, params: dict, season_length: int, seed: int):
    if algorithm not in MODELS:
        raise ValueError(f"Unknown forecasting model '{algorithm}'")
    return MODELS[algorithm](**{**params, "season_length": season_length, "seed": seed})


# ------------------------------------------------------------------ scoring

def scores(actual: np.ndarray, pred: np.ndarray, train: np.ndarray, m: int, lo=None, hi=None) -> dict:
    err = actual - pred
    out = {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
           "smape": float(np.mean(2 * np.abs(err) / np.maximum(np.abs(actual) + np.abs(pred), 1e-12)) * 100)}
    if np.all(actual != 0):
        out["mape"] = float(np.mean(np.abs(err / actual)) * 100)
    m = m if len(train) > m else 1
    scale = np.mean(np.abs(train[m:] - train[:-m])) if len(train) > m else 0
    if scale > 0:
        out["mase"] = out["mae"] / float(scale)
    if lo is not None and hi is not None and np.all(np.isfinite(lo)):
        out["interval_coverage"] = float(np.mean((actual >= lo) & (actual <= hi)))
    return out


def _dates(idx) -> list[str]:
    return [d.isoformat() for d in idx]


class ForecastModel:
    """Saved bundle: the model refitted on the whole series, ready to forecast the next periods."""

    task = "forecasting"
    features: list[str] = []

    def __init__(self, model, series: pd.Series, freq: str, horizon: int, level: float, target: str, date_col: str):
        self.model, self.freq, self.horizon, self.level = model, freq, horizon, level
        self.last = series.index[-1]
        self.target, self.date_col = target, date_col

    def forecast(self, h: int | None = None) -> list[dict]:
        h = int(h or self.horizon)
        if not 1 <= h <= 1000:
            raise ValueError("Horizon must be between 1 and 1000 periods")
        mean, lo, hi = self.model.forecast(h, self.level)
        dates = pd.date_range(self.last, periods=h + 1, freq=self.freq)[1:]
        clean = lambda a: [None if not np.isfinite(v) else float(v) for v in a]  # noqa: E731
        return [{"date": d.isoformat(), "forecast": f, "lower": lo_, "upper": hi_}
                for d, f, lo_, hi_ in zip(dates, clean(mean), clean(lo), clean(hi), strict=True)]

    def predict(self, df: pd.DataFrame) -> list:
        h = int(df["horizon"].iloc[0]) if "horizon" in df.columns and len(df) else None
        return self.forecast(h)

    def predict_proba(self, df: pd.DataFrame):
        return None


def run_forecast(df: pd.DataFrame, cfg: dict, algorithm: str, params: dict, seed: int, progress=lambda *_: None):
    """Holdout-evaluate, refit on everything, forecast ahead. Returns (metrics, results, bundle)."""
    fc = cfg.get("forecast") or {}
    target, date_col = cfg.get("target"), fc.get("date_column")
    if not date_col:
        raise ValueError("Choose the date column")
    h = int(fc.get("horizon", 12))
    level = float(fc.get("interval", 0.9))
    if not 1 <= h <= 1000:
        raise ValueError("Horizon must be between 1 and 1000 periods")
    if not 0.5 <= level < 1:
        raise ValueError("Interval level must be between 0.5 and 0.99")
    y, freq, filled = prepare_series(df, date_col, target, fc.get("frequency") or None, fc.get("aggregate", "sum"))
    m = int(fc.get("season_length") or FREQS[freq][1])
    if len(y) < 2 * h + 8:
        raise ValueError(f"The series has {len(y)} {FREQS[freq][0]} periods; a horizon of {h} needs at least {2 * h + 8}")
    train, test = y.iloc[:-h], y.iloc[-h:]

    progress(0.3, f"Fitting on {len(train)} periods, holding out the last {h}")
    model = build(algorithm, params, m, seed).fit(train)
    mean, lo, hi = model.forecast(h, level)
    base = SeasonalNaive(m).fit(train).forecast(h, level)[0]
    s = scores(test.to_numpy(), mean, train.to_numpy(), m, lo, hi)
    b = scores(test.to_numpy(), base, train.to_numpy(), m)
    metrics = {f"test_{k}": v for k, v in s.items()} | {f"baseline_{k}": v for k, v in b.items() if k in ("mae", "rmse", "mase")}

    progress(0.7, "Refitting on the whole series and forecasting ahead")
    final = build(algorithm, params, m, seed).fit(y)
    bundle = ForecastModel(final, y, freq, h, level, target, date_col)
    future = bundle.forecast(h)
    shown = y.iloc[-min(len(y), max(5 * h, 120)):]
    clean = lambda a: [None if not np.isfinite(v) else float(v) for v in a]  # noqa: E731
    results = {
        "forecast": {
            "frequency": freq, "frequency_label": FREQS[freq][0], "season_length": m, "horizon": h, "interval": level,
            "periods": len(y), "filled_periods": filled, "aggregate": fc.get("aggregate", "sum"),
            "history": {"dates": _dates(shown.index), "values": clean(shown.to_numpy())},
            "holdout": {"dates": _dates(test.index), "actual": clean(test.to_numpy()), "predicted": clean(mean),
                        "lower": clean(lo), "upper": clean(hi), "baseline": clean(base)},
            "future": future,
            "model": getattr(final, "used", None),
        },
        "split_sizes": {"train": len(train), "val": 0, "test": h},
    }
    return metrics, results, bundle
