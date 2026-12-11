"""Why a model predicts what it does, and how far its probabilities can be trusted.

- SHAP values: how much each feature pushed each prediction up or down (tree models use the exact
  TreeExplainer; others a sampled explainer against a small background from the training rows).
- Partial dependence: the average prediction as one feature moves, others held as they are.
- Calibration: whether a predicted 70% really happens about 70% of the time, with an optional
  sigmoid or isotonic correction fitted by cross-validation on the training rows only.
- Decision threshold: for two classes, the probability cut-off that maximises a chosen metric,
  picked on validation rows (or out-of-fold training predictions), never on the test rows.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from sklearn import metrics as M

TREE_LIBS = ("xgboost", "lightgbm", "catboost")


# ------------------------------------------------------------------ SHAP

def _is_tree(est) -> bool:
    name = type(est).__module__
    return any(name.startswith(lib) for lib in TREE_LIBS) or type(est).__name__ in {
        "RandomForestClassifier", "RandomForestRegressor", "ExtraTreesClassifier", "ExtraTreesRegressor",
        "DecisionTreeClassifier", "DecisionTreeRegressor", "GradientBoostingClassifier", "GradientBoostingRegressor",
        "HistGradientBoostingClassifier", "HistGradientBoostingRegressor"}


def _model_fn(est, task: str):
    if task == "classification" and hasattr(est, "predict_proba"):
        return est.predict_proba
    return est.predict


def shap_values(est, X: pd.DataFrame, background: pd.DataFrame, task: str, budget_s: float | None = None, seed: int = 0):
    """Returns (values, base) with values shaped (rows, features, outputs), or None when it fails.
    The model-agnostic explainer works in chunks and stops at the time budget, so fewer rows may come back."""
    import shap

    if budget_s is None:
        budget_s = float(os.environ.get("KERNIQ_EXPLAIN_SECONDS", "30"))
    X = X.astype(float)
    background = background.astype(float)
    t0 = time.time()
    try:
        if _is_tree(est) and type(est).__name__ not in ("HistGradientBoostingClassifier", "HistGradientBoostingRegressor"):
            exp = shap.TreeExplainer(est, background, feature_perturbation="interventional", model_output="raw") \
                if task == "regression" else shap.TreeExplainer(est)
            sv = exp(X, check_additivity=False)
            vals, base = np.asarray(sv.values, dtype=float), np.asarray(sv.base_values, dtype=float)
        else:
            bg = background.iloc[:40]
            exp = shap.Explainer(_model_fn(est, task), shap.maskers.Independent(bg, max_samples=len(bg)),
                                 algorithm="permutation", seed=seed)
            parts_v, parts_b = [], []
            for start in range(0, len(X), 10):
                sv = exp(X.iloc[start:start + 10], max_evals=max(2 * X.shape[1] + 1, 100), silent=True)
                parts_v.append(np.asarray(sv.values, dtype=float))
                parts_b.append(np.asarray(sv.base_values, dtype=float))
                if time.time() - t0 > budget_s:
                    break
            vals, base = np.concatenate(parts_v), np.concatenate(parts_b)
    except Exception:  # noqa: BLE001 - explanations are a bonus; training must not fail because of them
        return None
    if vals.ndim == 2:
        vals = vals[:, :, None]
    return vals, base


def explain(est, X: pd.DataFrame, X_background: pd.DataFrame, task: str, classes: list | None, seed: int,
            rows: int = 200, top: int = 12) -> dict | None:
    rng = np.random.default_rng(seed)
    Xs = X.iloc[rng.choice(len(X), size=min(rows, len(X)), replace=False)].reset_index(drop=True)
    bg = X_background.iloc[rng.choice(len(X_background), size=min(100, len(X_background)), replace=False)].reset_index(drop=True)
    res = shap_values(est, Xs, bg, task, seed=seed)
    if res is None:
        return None
    vals, _ = res
    Xs = Xs.iloc[:len(vals)]
    n_out = vals.shape[2]
    # For two classes, explain the positive class; for more, rank features by the mean over classes.
    out_idx = 1 if n_out == 2 else 0
    glob = np.abs(vals).mean(axis=(0, 2)) if n_out > 2 else np.abs(vals[:, :, out_idx]).mean(axis=0)
    order = np.argsort(glob)[::-1][:top]
    cols = list(X.columns)
    bees = []
    for j in order[:10]:
        x = Xs.iloc[:, j].to_numpy(dtype=float)
        lo, hi = np.nanpercentile(x, 5), np.nanpercentile(x, 95)
        scaled = np.clip((x - lo) / (hi - lo), 0, 1) if hi > lo else np.full(len(x), 0.5)
        sv = vals[:, j, out_idx] if n_out <= 2 else np.abs(vals[:, j, :]).mean(axis=1)
        bees.append({"feature": cols[j], "shap": np.round(sv, 5).tolist(), "value": np.round(np.nan_to_num(scaled, nan=0.5), 3).tolist()})
    binary = task == "classification" and classes and len(classes) == 2
    explained = classes[1] if binary else None
    # Tree boosters explain the raw score (log-odds) of the positive class; the rest explain probabilities.
    units = "target" if task == "regression" else "log-odds" if n_out == 1 else "probability"
    return {"method": "tree" if _is_tree(est) else "permutation", "rows": len(Xs), "units": units,
            "global": [{"feature": cols[j], "mean_abs_shap": float(glob[j])} for j in order],
            "beeswarm": bees, "output": explained, "multiclass": n_out > 2}


def explain_rows(bundle, df: pd.DataFrame, top: int = 8) -> list[dict] | None:
    """Per-row contributions for predictions made with a saved model."""
    bg = getattr(bundle, "background", None)
    if bg is None:
        return None
    X = bundle._prepare(df)
    res = shap_values(bundle.estimator, X, bg, bundle.task, budget_s=20)
    if res is None:
        return None
    vals, base = res
    n_out = vals.shape[2]
    out = []
    for i in range(len(X)):
        # Two classes: the positive one. More: the class the model leans to. Regression: the value itself.
        k = 0 if n_out == 1 else 1 if n_out == 2 else int(np.argmax(vals[i].sum(axis=0) + (base[i] if base.ndim > 1 else 0)))
        contrib = vals[i, :, k]
        order = np.argsort(np.abs(contrib))[::-1][:top]
        b = base[i, k] if base.ndim > 1 else np.ravel(base)[min(i, base.size - 1)]
        out.append({"base": float(b), "output": k,
                    "contributions": [{"feature": X.columns[j], "value": _jsonable(X.iloc[i, j]), "shap": float(contrib[j])} for j in order]})
    return out


def _jsonable(v):
    v = v.item() if hasattr(v, "item") else v
    return None if isinstance(v, float) and not np.isfinite(v) else v


# ------------------------------------------------------------------ partial dependence

def partial_dependence(est, X: pd.DataFrame, features: list[str], task: str, classes: list | None, seed: int,
                       grid: int = 30, rows: int = 500) -> list[dict]:
    from sklearn.inspection import partial_dependence as pd_

    rng = np.random.default_rng(seed)
    Xs = X.iloc[rng.choice(len(X), size=min(rows, len(X)), replace=False)].reset_index(drop=True)
    Xs = Xs.astype({c: float for c in Xs.columns if pd.api.types.is_integer_dtype(Xs[c])})
    out = []
    for f in features:
        if f not in Xs.columns or Xs[f].nunique() < 2:
            continue
        try:
            r = pd_(est, Xs, [f], grid_resolution=grid, kind="average",
                    response_method="predict_proba" if task == "classification" and hasattr(est, "predict_proba") else "auto")
        except (ValueError, TypeError, AttributeError):
            continue
        avg = np.asarray(r["average"], dtype=float)
        x = np.asarray(r["grid_values"][0], dtype=float)
        if task == "classification" and avg.shape[0] > 1:
            names = classes or [str(i) for i in range(avg.shape[0])]
            lines = {str(names[i]): avg[i].tolist() for i in range(min(avg.shape[0], 6))}
        else:
            label = (classes[1] if classes and len(classes) == 2 else None) if task == "classification" else "prediction"
            lines = {str(label or "prediction"): avg[0].tolist()}
        out.append({"feature": f, "x": x.tolist(), "lines": lines})
    return out


# ------------------------------------------------------------------ calibration and threshold

def calibration_report(y, proba: np.ndarray, bins: int = 10) -> dict:
    from sklearn.calibration import calibration_curve

    p = proba[:, 1]
    frac, mean = calibration_curve(y, p, n_bins=bins, strategy="quantile")
    return {"mean_predicted": mean.tolist(), "fraction_positive": frac.tolist(), "brier": float(M.brier_score_loss(y, p))}


THRESHOLD_METRICS = {
    "f1": lambda y, p: M.f1_score(y, p, zero_division=0),
    "balanced_accuracy": M.balanced_accuracy_score,
    "youden": lambda y, p: M.recall_score(y, p, zero_division=0) + M.recall_score(1 - np.asarray(y), 1 - np.asarray(p), zero_division=0) - 1,
    "mcc": M.matthews_corrcoef,
    "accuracy": M.accuracy_score,
}


def best_threshold(y, p1: np.ndarray, metric: str) -> tuple[float, dict]:
    """Scan thresholds on held-out probabilities; returns the best and the curve for the chart."""
    y = np.asarray(y).astype(int)
    grid = np.unique(np.quantile(p1, np.linspace(0.01, 0.99, 99)))
    fn = THRESHOLD_METRICS[metric]
    curve = {"threshold": [], "precision": [], "recall": [], "f1": [], "score": []}
    best, best_s = 0.5, -np.inf
    for t in grid:
        pred = (p1 >= t).astype(int)
        s = float(fn(y, pred))
        curve["threshold"].append(float(t))
        curve["precision"].append(float(M.precision_score(y, pred, zero_division=0)))
        curve["recall"].append(float(M.recall_score(y, pred, zero_division=0)))
        curve["f1"].append(float(M.f1_score(y, pred, zero_division=0)))
        curve["score"].append(s)
        if s > best_s:
            best, best_s = float(t), s
    at_half = float(fn(y, (p1 >= 0.5).astype(int)))
    return best, {"curve": curve, "metric": metric, "best": best, "best_score": best_s, "score_at_0_5": at_half}


class Thresholded:
    """A fitted binary classifier that predicts the positive class from a tuned probability cut-off."""

    def __init__(self, est, threshold: float):
        self.est, self.threshold = est, float(threshold)
        self.classes_ = est.classes_

    def predict(self, X):
        return np.where(self.est.predict_proba(X)[:, 1] >= self.threshold, self.classes_[1], self.classes_[0])

    def predict_proba(self, X):
        return self.est.predict_proba(X)

    def __getattr__(self, name):  # feature_importances_, coef_, ... of the wrapped model
        if name in ("est", "threshold", "classes_"):
            raise AttributeError(name)
        return getattr(self.est, name)
