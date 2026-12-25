"""Classic ML training: split, leak-free preprocessing, optional search and CV, evaluation, export."""

from __future__ import annotations

import importlib
import time

import joblib
import numpy as np
import pandas as pd
from sklearn import metrics as M
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    ParameterGrid,
    ParameterSampler,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)

from kerniq_api.catalog import ALGORITHMS, PREPROCESSING_STEPS, SUPERVISED
from kerniq_api.models import ArtifactKind
from kerniq_api.runtime import Run, experiment_dir
from kerniq_classic import automl, insights
from kerniq_classic.data import load_frame
from kerniq_classic.model import KerniqModel
from kerniq_classic.preprocess import FeaturePipeline, TargetEncoder, apply_row_steps, apply_train_row_steps, load_tables

MAX_POINTS = 1000
PROGRESS_EVERY_S = 1.0  # progress writes to the database, and small models fit in milliseconds


def build_estimator(algorithm: str, params: dict, seed: int):
    spec = ALGORITHMS[algorithm]
    if spec.get("ensemble"):
        return build_ensemble(algorithm, params, seed)
    module, cls = spec["cls"].split(":")
    Est = getattr(importlib.import_module(module), cls)
    clean = {}
    for p in spec["params"]:
        v = params.get(p["name"], p["default"])
        if v is None or v == "" or v in ("none", "default"):
            continue
        if p["name"] == "hidden_layer_sizes":
            v = tuple(int(u) for u in str(v).replace(" ", "").split(",") if u)
        elif v in ("True", "False"):
            v = v == "True"
        elif p["type"] == "int":
            v = int(v)
        elif p["type"] == "float":
            v = float(v)
        elif p["type"] == "choice" and isinstance(v, str) and v.replace(".", "", 1).isdigit():
            v = float(v) if "." in v else int(v)
        clean[p["name"]] = v
    import inspect

    sig = inspect.signature(Est.__init__).parameters
    if "random_state" in sig and not ({"random_state", "random_seed"} & clean.keys()):
        clean["random_state"] = seed
    if spec["cls"].startswith("catboost"):
        clean.setdefault("allow_writing_files", False)
    return Est(**clean)


def build_ensemble(algorithm: str, params: dict, seed: int):
    spec = ALGORITHMS[algorithm]
    module, cls = spec["cls"].split(":")
    Est = getattr(importlib.import_module(module), cls)
    defaults = {p["name"]: p["default"] for p in spec["params"]}
    names = params.get("estimators") or defaults["estimators"]
    if isinstance(names, str):
        names = [n.strip() for n in names.split(",") if n.strip()]
    allowed = next(p["choices"] for p in spec["params"] if p["name"] == "estimators")
    bad = [n for n in names if n not in allowed]
    if bad or len(names) < 2:
        raise ValueError(f"An ensemble needs at least two of: {', '.join(allowed)}" + (f" (unknown: {', '.join(bad)})" if bad else ""))
    members = []
    for n in dict.fromkeys(names):
        est = build_estimator(n, {}, seed)
        if n == "svm":
            est.set_params(probability=True)  # soft voting and stacking need probabilities
        members.append((n, est))
    kw = {"estimators": members}
    if "voting" in defaults:
        kw["voting"] = params.get("voting", defaults["voting"])
    if "final_estimator" in defaults:
        kw["final_estimator"] = build_estimator(params.get("final_estimator", defaults["final_estimator"]), {}, seed)
        kw["cv"] = int(params.get("cv", defaults["cv"]))
        kw["passthrough"] = str(params.get("passthrough", defaults["passthrough"])) in ("True", "true", "1")
    kw["n_jobs"] = 1
    return Est(**kw)


def _calibrate_and_threshold(run, cfg, est, algorithm, params, seed, Xtr, ytr, Xva, yva, results):
    """Optional probability calibration (fitted by CV on training rows) and, for two classes, a tuned cut-off."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import cross_val_predict

    cal = (cfg.get("calibration") or {}).get("method", "none")
    thr_metric = (cfg.get("threshold") or {}).get("metric", "none")
    binary = ytr.nunique() == 2
    folds = int(min(5, ytr.value_counts().min()))
    if cal in ("sigmoid", "isotonic"):
        if folds < 2:
            raise ValueError("Calibration needs at least two rows of each class in the training split")
        run.progress(0.82, f"Calibrating probabilities ({cal})")
        before = None
        if binary and Xva is not None and hasattr(est, "predict_proba"):
            before = float(M.brier_score_loss(yva, est.predict_proba(Xva)[:, 1]))
        est = CalibratedClassifierCV(build_estimator(algorithm, params, seed), method=cal, cv=folds).fit(Xtr, ytr)
        info = {"method": cal}
        if before is not None:
            info.update(brier_validation_before=before, brier_validation_after=float(M.brier_score_loss(yva, est.predict_proba(Xva)[:, 1])))
        results["calibration"] = info
    if thr_metric != "none":
        if not binary:
            raise ValueError("Threshold tuning works for two classes")
        if not hasattr(est, "predict_proba"):
            raise ValueError("This model doesn't give probabilities, so its threshold can't be tuned")
        if thr_metric not in insights.THRESHOLD_METRICS:
            raise ValueError(f"Threshold metric must be one of {', '.join(insights.THRESHOLD_METRICS)}")
        run.progress(0.85, "Tuning the decision threshold")
        if Xva is not None and len(Xva) >= 20:
            p1, y_h, source = est.predict_proba(Xva)[:, 1], yva, "validation rows"
        else:
            p1 = cross_val_predict(build_estimator(algorithm, params, seed), Xtr, ytr, cv=max(2, folds), method="predict_proba")[:, 1]
            y_h, source = ytr, "out-of-fold training predictions"
        t, info = insights.best_threshold(y_h, p1, thr_metric)
        results["threshold"] = {**info, "chosen_on": source}
        est = insights.Thresholded(est, t)
    return est


def default_metric(task: str) -> str:
    return {"classification": "f1_weighted", "regression": "neg_root_mean_squared_error"}.get(task, "")


def make_cv(cv_cfg: dict, task: str, seed: int, groups=None, folds_default: int = 3):
    """Cross-validation splitter. Strategies: auto (stratified for classification), kfold, stratified,
    repeated, group (rows with the same group never split across folds) and timeseries (train on the past only)."""
    folds = max(2, int(cv_cfg.get("folds") or folds_default))
    strategy = cv_cfg.get("strategy", "auto")
    cls = task == "classification"
    if strategy == "auto":
        strategy = "group" if groups is not None else "stratified" if cls else "kfold"
    if strategy == "kfold":
        return KFold(folds, shuffle=True, random_state=seed)
    if strategy == "stratified":
        if not cls:
            raise ValueError("Stratified folds need a classification target")
        return StratifiedKFold(folds, shuffle=True, random_state=seed)
    if strategy == "repeated":
        reps = int(cv_cfg.get("repeats") or 3)
        return (RepeatedStratifiedKFold if cls else RepeatedKFold)(n_splits=folds, n_repeats=reps, random_state=seed)
    if strategy == "group":
        if groups is None:
            raise ValueError("Group folds need a group column in the split settings")
        return StratifiedGroupKFold(folds, shuffle=True, random_state=seed) if cls else GroupKFold(folds)
    if strategy == "timeseries":
        return TimeSeriesSplit(folds)
    raise ValueError(f"Unknown cross-validation strategy {strategy!r}")


# ------------------------------------------------------------------ search

def _try_candidates(run: Run, method, candidates, est, base_params, X, y, scoring, cv, groups):
    """Score each combination with cross-validation. Picks the same winner as GridSearchCV and
    RandomizedSearchCV, but reports progress (and notices a cancelled run) between combinations."""
    label, total, folds = f"{method.title()} search", len(candidates), cv.get_n_splits(X, y, groups)
    run.progress(0.2, f"{label}: {total:,} combinations × {folds} folds = {total * folds:,} fits")
    best_score, best_params, error, reported = None, None, None, time.monotonic()
    for i, params in enumerate(candidates):
        try:
            score = float(cross_val_score(clone(est).set_params(**params), X, y, scoring=scoring, cv=cv, groups=groups).mean())
        except ValueError as exc:  # settings that don't go together, such as a solver without l1 support
            score, error = float("nan"), exc
        if np.isfinite(score):
            run.log("search_score", i, score)
            if best_score is None or score > best_score:
                best_score, best_params = score, params
        if i + 1 == total or time.monotonic() - reported >= PROGRESS_EVERY_S:
            reported = time.monotonic()
            run.progress(0.2 + 0.5 * (i + 1) / total, f"{label}, combination {i + 1:,} of {total:,}")
    if best_params is None:
        raise ValueError(f"None of the {total:,} combinations could be trained. Last error: {error or 'the score was not a number'}")
    return {**base_params, **best_params}, {"best_score": best_score, "metric": scoring, "best_params": best_params, "trials": total}


def search_params(run: Run, algorithm, base_params, search, X, y, task, seed, cv_cfg, groups=None):
    method = search.get("method", "none")
    if method == "none":
        return base_params, None
    scoring = search.get("metric") or cv_cfg.get("metric") or default_metric(task)
    cv = make_cv(cv_cfg, task, seed, groups)
    spec = {p["name"]: p for p in ALGORITHMS[algorithm]["params"]}
    space = search.get("space") or {}
    if not space:
        raise ValueError("Choose at least one hyperparameter to search")
    n_trials = int(search.get("n_trials", 20))
    est = build_estimator(algorithm, base_params, seed)

    if method in ("grid", "random"):
        grid = {}
        for name, values in space.items():
            if isinstance(values, dict):  # range -> sample points
                p = spec[name]
                lo, hi = float(values["min"]), float(values["max"])
                pts = np.geomspace(lo, hi, 5) if p.get("log") else np.linspace(lo, hi, 5)
                values = sorted({int(round(v)) for v in pts}) if p["type"] == "int" else [float(v) for v in pts]
            grid[name] = values
        candidates = ParameterGrid(grid) if method == "grid" else ParameterSampler(grid, n_trials, random_state=seed)
        return _try_candidates(run, method, candidates, est, base_params, X, y, scoring, cv, groups)

    # Bayesian optimisation with Optuna
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = dict(base_params)
        for name, rng in space.items():
            p = spec[name]
            if isinstance(rng, list):
                params[name] = trial.suggest_categorical(name, rng)
            elif p["type"] == "int":
                params[name] = trial.suggest_int(name, int(rng["min"]), int(rng["max"]), log=bool(p.get("log")))
            else:
                params[name] = trial.suggest_float(name, float(rng["min"]), float(rng["max"]), log=bool(p.get("log")))
        score = cross_val_score(build_estimator(algorithm, params, seed), X, y, scoring=scoring, cv=cv, groups=groups).mean()
        run.log("search_score", trial.number, float(score))
        run.progress(0.2 + 0.5 * (trial.number + 1) / n_trials, f"Bayesian search, trial {trial.number + 1} of {n_trials}")
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return {**base_params, **study.best_params}, {"best_score": float(study.best_value), "metric": scoring,
                                                  "best_params": study.best_params, "trials": n_trials}


# ------------------------------------------------------------------ evaluation

def _sample_idx(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).choice(n, size=min(n, MAX_POINTS), replace=False)


def eval_classification(est, X, y, classes) -> tuple[dict, dict]:
    pred = est.predict(X)
    m = {
        "accuracy": M.accuracy_score(y, pred),
        "precision": M.precision_score(y, pred, average="weighted", zero_division=0),
        "recall": M.recall_score(y, pred, average="weighted", zero_division=0),
        "f1": M.f1_score(y, pred, average="weighted", zero_division=0),
        "f1_macro": M.f1_score(y, pred, average="macro", zero_division=0),
        "balanced_accuracy": M.balanced_accuracy_score(y, pred),
        "mcc": M.matthews_corrcoef(y, pred),
        "cohen_kappa": M.cohen_kappa_score(y, pred),
    }
    labels = sorted(np.unique(np.concatenate([np.asarray(y), np.asarray(pred)])).tolist())
    names = [classes[i] if classes and 0 <= i < len(classes) else str(i) for i in labels]
    r = {"confusion_matrix": {"labels": names, "matrix": M.confusion_matrix(y, pred, labels=labels).tolist()},
         "per_class": {names[i]: {"precision": float(p), "recall": float(rc), "f1": float(f), "support": int(s)}
                       for i, (p, rc, f, s) in enumerate(zip(*M.precision_recall_fscore_support(y, pred, labels=labels, zero_division=0), strict=True))}}
    if hasattr(est, "predict_proba"):
        try:
            proba = est.predict_proba(X)
            if proba.shape[1] == 2:
                m["roc_auc"] = M.roc_auc_score(y, proba[:, 1])
                fpr, tpr, _ = M.roc_curve(y, proba[:, 1])
                prec, rec, _ = M.precision_recall_curve(y, proba[:, 1])
                step = max(1, len(fpr) // 200)
                r["roc_curve"] = {"fpr": fpr[::step].tolist(), "tpr": tpr[::step].tolist()}
                step = max(1, len(prec) // 200)
                r["pr_curve"] = {"precision": prec[::step].tolist(), "recall": rec[::step].tolist()}
                m["average_precision"] = M.average_precision_score(y, proba[:, 1])
            else:
                m["roc_auc"] = M.roc_auc_score(y, proba, multi_class="ovr", labels=est.classes_)
            m["log_loss"] = M.log_loss(y, proba, labels=est.classes_)
        except ValueError:
            pass  # e.g. a class missing from this split
    return {k: float(v) for k, v in m.items()}, r


def eval_regression(est, X, y, seed) -> tuple[dict, dict]:
    pred = est.predict(X)
    mse = M.mean_squared_error(y, pred)
    m = {"mae": M.mean_absolute_error(y, pred), "mse": mse, "rmse": float(np.sqrt(mse)), "r2": M.r2_score(y, pred),
         "median_ae": M.median_absolute_error(y, pred), "max_error": M.max_error(y, pred), "explained_variance": M.explained_variance_score(y, pred)}
    if (np.asarray(y) > -1).all() and (np.asarray(pred) > -1).all():
        m["rmsle"] = float(np.sqrt(M.mean_squared_log_error(y, pred)))
    if (np.asarray(y) != 0).all():
        m["mape"] = M.mean_absolute_percentage_error(y, pred)
    idx = _sample_idx(len(y), seed)
    yv, pv = np.asarray(y)[idx], np.asarray(pred)[idx]
    return {k: float(v) for k, v in m.items()}, {"pred_vs_actual": {"actual": yv.tolist(), "predicted": pv.tolist()},
                                                 "residuals": (yv - pv).tolist()}


def projection(X: pd.DataFrame, seed: int) -> np.ndarray:
    idx = _sample_idx(len(X), seed)
    arr = np.asarray(X, dtype=float)[idx]
    arr = np.nan_to_num(arr)
    return idx, PCA(n_components=2, random_state=seed).fit_transform(arr) if arr.shape[1] > 2 else arr


def feature_importance(est, columns) -> list[dict] | None:
    vals = None
    if hasattr(est, "feature_importances_"):
        vals = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_"):
        coef = np.asarray(est.coef_, dtype=float)
        vals = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
    if vals is None or len(vals) != len(columns):
        return None
    order = np.argsort(vals)[::-1][:30]
    return [{"feature": columns[i], "importance": float(vals[i])} for i in order]


def log_training_curves(run: Run, est) -> None:
    """Record per-iteration validation curves that boosting libraries keep after fit."""
    curves = {}
    if hasattr(est, "evals_result_") and est.evals_result_:  # XGBoost / LightGBM
        res = est.evals_result_() if callable(est.evals_result_) else est.evals_result_
        for split, metrics in res.items():
            for name, values in metrics.items():
                curves[f"{split}_{name}"] = values
    elif hasattr(est, "get_evals_result"):  # CatBoost
        for split, metrics in est.get_evals_result().items():
            for name, values in metrics.items():
                curves[f"{split}_{name}"] = values
    elif hasattr(est, "train_score_"):  # sklearn GradientBoosting
        curves["train_loss"] = est.train_score_
    for name, values in curves.items():
        step = max(1, len(values) // 300)
        for i in range(0, len(values), step):
            run.log(name, i, float(values[i]))


# ------------------------------------------------------------------ main

def train(run: Run) -> None:
    cfg = run.config
    task, algorithm = cfg["task"], cfg["algorithm"]
    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)
    steps = cfg.get("preprocessing") or []
    split = cfg.get("split") or {}

    path, fmt = run.dataset_path()
    run.progress(0.02, "Loading data")
    df = load_frame(path, fmt)
    df = apply_row_steps(df, steps, load_tables(steps))
    if task == "forecasting":
        return _train_forecast(run, cfg, df, algorithm, seed)
    if task == "regression" and len(cfg.get("targets") or []) >= 2:
        return _train_multi(run, cfg, df, steps, algorithm, seed)
    supervised = task in SUPERVISED
    target = cfg.get("target")
    if supervised:
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' isn't in the data")
        df = df[df[target].notna()].reset_index(drop=True)
    features = [c for c in (cfg.get("features") or df.columns.tolist()) if c != target and c in df.columns]
    if not features:
        raise ValueError("No feature columns selected")
    automl_why = None
    if algorithm == "automl":
        if task not in ("classification", "regression"):
            raise ValueError("AutoML covers classification and regression")
        fit_steps = [st for st in steps if PREPROCESSING_STEPS.get(st.get("type"), {}).get("stage") != "rows"]
        if not fit_steps and (cfg.get("automl") or {}).get("recommend_preprocessing", True):
            rec, automl_why = automl.recommend(df, features, task)
            df = apply_row_steps(df, [st for st in rec if PREPROCESSING_STEPS[st["type"]]["stage"] == "rows"])
            features = [c for c in features if c in df.columns]
            steps = steps + rec
    X_all = df[features]
    y_all = df[target] if supervised else None
    if len(df) < 10:
        raise ValueError(f"Only {len(df)} rows after preprocessing; need at least 10")

    tenc = TargetEncoder()
    if task == "classification":
        y_all = tenc.fit_transform(y_all)
        if y_all.nunique() < 2:
            raise ValueError("The target has only one class")
    elif task == "regression":
        y_all = pd.to_numeric(y_all, errors="raise")

    # ---- split before anything learns from the data
    test_size = float(split.get("test_size", 0.2))
    val_size = float(split.get("val_size", 0.1)) if supervised else 0.0
    method = split.get("method", "random")
    groups_all = None
    if method == "group":
        gcol = split.get("group_by")
        if gcol not in df.columns:
            raise ValueError("Choose the group column for a group split")
        groups_all = df[gcol].astype(str).reset_index(drop=True)
    if method == "time":
        order_col = split.get("order_by")
        if order_col not in df.columns:
            raise ValueError("Choose the column that orders rows in time")
        key = df[order_col] if pd.api.types.is_numeric_dtype(df[order_col]) else pd.to_datetime(df[order_col], errors="coerce").fillna(pd.Timestamp.min)
        order = np.argsort(key.to_numpy(), kind="stable")
        X_all, y_all = X_all.iloc[order].reset_index(drop=True), (y_all.iloc[order].reset_index(drop=True) if supervised else None)
    stratify = y_all if (task == "classification" and method == "random" and split.get("stratify", True) and y_all.value_counts().min() >= 2) else None

    def cut(X, y, frac, strat, groups):
        """Split off the last (time), a group-disjoint (group) or a random share of rows."""
        if method == "time":
            n = len(X) - int(round(len(X) * frac))
            return X.iloc[:n], X.iloc[n:], y.iloc[:n], y.iloc[n:], None, None
        if method == "group":
            tr, te = next(GroupShuffleSplit(1, test_size=frac, random_state=seed).split(X, y, groups))
            return X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te], groups.iloc[tr], groups.iloc[te]
        a, b, c, d = train_test_split(X, y, test_size=frac, random_state=seed, stratify=strat)
        return a, b, c, d, None, None

    g_train = None
    if supervised and test_size > 0:
        X_tmp, X_test, y_tmp, y_test, g_tmp, _ = cut(X_all, y_all, test_size, stratify, groups_all)
        strat2 = y_tmp if stratify is not None and y_tmp.value_counts().min() >= 2 else None
        if val_size > 0:
            X_train, X_val, y_train, y_val, g_train, _ = cut(X_tmp, y_tmp, val_size / (1 - test_size), strat2, g_tmp)
        else:
            X_train, y_train, X_val, y_val, g_train = X_tmp, y_tmp, None, None, g_tmp
    else:
        X_train, y_train, X_val, y_val, X_test, y_test, g_train = X_all, y_all, None, None, None, None, groups_all
    sizes = {"train": len(X_train), "validation": 0 if X_val is None else len(X_val), "test": 0 if X_test is None else len(X_test)}

    run.progress(0.1, "Fitting preprocessing on the training split")
    pre = FeaturePipeline(steps, task).fit(X_train.reset_index(drop=True), None if y_train is None else y_train.reset_index(drop=True))
    Xtr = pre.transform(X_train.reset_index(drop=True))
    ytr = None if y_train is None else y_train.reset_index(drop=True)
    Xtr, ytr = apply_train_row_steps(Xtr, ytr, steps, task, seed)
    Xva = None if X_val is None else pre.transform(X_val.reset_index(drop=True))
    Xte = None if X_test is None else pre.transform(X_test.reset_index(drop=True))

    automl_info = None
    if algorithm == "automl":
        a_cv = dict(cfg.get("cv") or {})
        if method == "time" and a_cv.get("strategy", "auto") == "auto":
            a_cv["strategy"] = "timeseries"
        groups_a = None if g_train is None else g_train.reset_index(drop=True)
        algorithm, automl_info = automl.select(run, cfg, X_train, y_train, groups_a, task, seed, steps,
                                               make_cv(a_cv, task, seed, groups_a), a_cv.get("metric") or default_metric(task),
                                               build_estimator, FeaturePipeline, apply_train_row_steps)
        automl_info["preprocessing"] = steps
        automl_info["preprocessing_reasons"] = automl_why or []

    run.running(f"Training {ALGORITHMS[algorithm]['label']}")
    params = dict(cfg.get("params") or {})
    search_info = None
    if supervised:
        groups_tr = None if g_train is None or len(g_train) != len(Xtr) else g_train.reset_index(drop=True)  # resampling breaks groups
        cv_cfg = dict(cfg.get("cv") or {})
        if method == "time" and cv_cfg.get("strategy", "auto") == "auto":
            cv_cfg["strategy"] = "timeseries"  # never validate on the past with a model trained on the future
        params, search_info = search_params(run, algorithm, params, cfg.get("search") or {}, Xtr, ytr, task, seed, cv_cfg, groups_tr)

    metrics: dict = {}
    results: dict = {"split_sizes": sizes, "features_in": features, "features_out": list(Xtr.columns), "params": params}
    if search_info:
        results["search"] = search_info
    if automl_info:
        results["automl"] = automl_info

    folds = int((cfg.get("cv") or {}).get("folds") or 0)
    if supervised and folds >= 2:
        run.progress(0.7, f"{folds}-fold cross-validation")
        cv = make_cv(cv_cfg, task, seed, groups_tr)
        scoring = cv_cfg.get("metric") or default_metric(task)
        scores = cross_val_score(build_estimator(algorithm, params, seed), Xtr, ytr, cv=cv, scoring=scoring, groups=groups_tr)
        for i, s in enumerate(scores):
            run.log(f"cv_{scoring}", i, float(s))
        metrics[f"cv_{scoring}_mean"], metrics[f"cv_{scoring}_std"] = float(scores.mean()), float(scores.std())

    run.progress(0.8, "Fitting final model")
    est = build_estimator(algorithm, params, seed)
    t0 = time.time()
    if task in SUPERVISED:
        fit_kwargs = {}
        lib = ALGORITHMS[algorithm]["cls"].split(":")[0]
        if Xva is not None and lib in ("xgboost", "lightgbm", "catboost"):
            if lib == "lightgbm":
                fit_kwargs.update(eval_X=(Xva,), eval_y=(y_val.reset_index(drop=True),))
            else:
                fit_kwargs["eval_set"] = [(Xva, y_val.reset_index(drop=True))]
            if lib == "xgboost":
                fit_kwargs["verbose"] = False
        est.fit(Xtr, ytr, **fit_kwargs)
        log_training_curves(run, est)
        if task == "classification":
            est = _calibrate_and_threshold(run, cfg, est, algorithm, params, seed, Xtr, ytr, Xva,
                                           None if y_val is None else y_val.reset_index(drop=True), results)
    elif task == "clustering":
        labels = est.fit_predict(Xtr)
    elif task == "dimensionality_reduction":
        embedding = est.fit_transform(Xtr)
    else:
        est.fit(Xtr)
    metrics["fit_seconds"] = round(time.time() - t0, 3)

    run.progress(0.9, "Evaluating")
    if task == "classification":
        tr_m, _ = eval_classification(est, Xtr, ytr, tenc.classes)
        metrics.update({f"train_{k}": v for k, v in tr_m.items()})
        if Xva is not None:
            va_m, _ = eval_classification(est, Xva, y_val.reset_index(drop=True), tenc.classes)
            metrics.update({f"val_{k}": v for k, v in va_m.items()})
        if Xte is not None:
            te_m, te_r = eval_classification(est, Xte, y_test.reset_index(drop=True), tenc.classes)
            metrics.update({f"test_{k}": v for k, v in te_m.items()})
            results.update(te_r)
        results["classes"] = tenc.classes
    elif task == "regression":
        tr_m, _ = eval_regression(est, Xtr, ytr, seed)
        metrics.update({f"train_{k}": v for k, v in tr_m.items()})
        if Xva is not None:
            va_m, _ = eval_regression(est, Xva, y_val.reset_index(drop=True), seed)
            metrics.update({f"val_{k}": v for k, v in va_m.items()})
        if Xte is not None:
            te_m, te_r = eval_regression(est, Xte, y_test.reset_index(drop=True), seed)
            metrics.update({f"test_{k}": v for k, v in te_m.items()})
            results.update(te_r)
    elif task == "clustering":
        labels = np.asarray(labels)
        n_clusters = len(set(labels) - {-1})
        metrics["n_clusters"] = n_clusters
        metrics["noise_points"] = int((labels == -1).sum())
        if 2 <= n_clusters < len(Xtr):
            sample = _sample_idx(len(Xtr), seed) if len(Xtr) > 10_000 else np.arange(len(Xtr))
            arr = np.nan_to_num(np.asarray(Xtr, dtype=float))
            metrics["silhouette"] = float(M.silhouette_score(arr[sample], labels[sample]))
            metrics["davies_bouldin"] = float(M.davies_bouldin_score(arr, labels))
            metrics["calinski_harabasz"] = float(M.calinski_harabasz_score(arr, labels))
        idx, pts = projection(Xtr, seed)
        results["cluster_sizes"] = {str(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True), strict=True)}
        results["projection"] = {"x": pts[:, 0].tolist(), "y": pts[:, 1].tolist(), "label": labels[idx].tolist()}
    elif task == "dimensionality_reduction":
        emb = np.asarray(embedding)
        if hasattr(est, "explained_variance_ratio_"):
            results["explained_variance"] = est.explained_variance_ratio_.tolist()
            metrics["explained_variance_total"] = float(est.explained_variance_ratio_.sum())
        idx = _sample_idx(len(emb), seed)
        results["projection"] = {"x": emb[idx, 0].tolist(), "y": (emb[idx, 1] if emb.shape[1] > 1 else np.zeros(len(idx))).tolist()}
        metrics["n_components"] = int(emb.shape[1])
    elif task == "anomaly_detection":
        pred = est.predict(Xtr)
        scores = est.decision_function(Xtr)
        metrics["anomalies"] = int((pred == -1).sum())
        metrics["anomaly_rate"] = float((pred == -1).mean())
        hist, edges = np.histogram(scores, bins=40)
        results["score_histogram"] = {"counts": hist.tolist(), "edges": edges.tolist()}
        idx, pts = projection(Xtr, seed)
        results["projection"] = {"x": pts[:, 0].tolist(), "y": pts[:, 1].tolist(), "label": pred[idx].tolist()}

    imp = feature_importance(est, list(Xtr.columns))
    if imp:
        results["feature_importance"] = imp
    if task in SUPERVISED and (cfg.get("explain") or {}).get("enabled", True):
        run.progress(0.92, "Explaining predictions")
        X_eval = Xte if Xte is not None else Xva if Xva is not None else Xtr
        y_eval = y_test if Xte is not None else y_val if Xva is not None else ytr
        if task == "classification" and len(tenc.classes or []) == 2 and hasattr(est, "predict_proba"):
            results["calibration"] = {**insights.calibration_report(np.asarray(y_eval), est.predict_proba(X_eval)),
                                      **results.get("calibration", {})}
        exp = insights.explain(est, X_eval, Xtr, task, tenc.classes, seed)
        if exp:
            results["explanations"] = exp
        ranked = [g["feature"] for g in (exp or {}).get("global", [])] or [f["feature"] for f in (imp or [])] or list(Xtr.columns)
        pd_feats = [f for f in ranked if pd.api.types.is_numeric_dtype(Xtr[f]) and Xtr[f].nunique() > 2][:4]
        pdp = insights.partial_dependence(est, X_eval, pd_feats, task, tenc.classes, seed)
        if pdp:
            results["partial_dependence"] = pdp

    run.progress(0.95, "Saving model")
    bundle = KerniqModel(task, features, steps, pre, est, tenc, target)
    if task in SUPERVISED:  # a small background sample lets predictions be explained later
        bundle.background = Xtr.sample(n=min(100, len(Xtr)), random_state=seed).reset_index(drop=True)
    out = experiment_dir(run.exp)
    path_joblib = out / "model.joblib"
    joblib.dump(bundle, path_joblib, compress=3)
    run.artifact(path_joblib, ArtifactKind.model, "joblib",
                 {"features": features, "target": target, "task": task, "classes": tenc.classes})
    run.complete(metrics, results)


def _train_forecast(run: Run, cfg: dict, df: pd.DataFrame, algorithm: str, seed: int) -> None:
    from kerniq_classic import forecast

    metrics, results, bundle = forecast.run_forecast(df, cfg, algorithm, cfg.get("params") or {}, seed, run.progress)
    run.progress(0.95, "Saving model")
    out = experiment_dir(run.exp)
    path_joblib = out / "model.joblib"
    joblib.dump(bundle, path_joblib, compress=3)
    run.artifact(path_joblib, ArtifactKind.model, "joblib",
                 {"features": [], "target": bundle.target, "task": "forecasting", "date_column": bundle.date_col,
                  "frequency": bundle.freq, "horizon": bundle.horizon})
    run.complete(metrics, results)




def _train_multi(run: Run, cfg: dict, df: pd.DataFrame, steps: list, algorithm: str, seed: int) -> None:
    """Regression on several numeric targets at once, scored per target and on average."""
    from sklearn.multioutput import MultiOutputRegressor

    from kerniq_api.codegen import NATIVE_MULTI  # estimators that fit a 2D target natively; the rest get one model per target
    from kerniq_classic.model import MultiTargetModel

    targets = list(cfg["targets"])
    missing = [t for t in targets if t not in df.columns]
    if missing:
        raise ValueError(f"Target columns not in the data: {', '.join(missing)}")
    df = df.dropna(subset=targets).reset_index(drop=True)
    features = [c for c in (cfg.get("features") or df.columns.tolist()) if c not in targets and c in df.columns]
    if not features:
        raise ValueError("No feature columns selected")
    if len(df) < 10:
        raise ValueError(f"Only {len(df)} rows have every target; need at least 10")
    Y = df[targets].apply(pd.to_numeric, errors="raise").astype(float)
    split = cfg.get("split") or {}
    test_size, val_size = float(split.get("test_size", 0.2)), float(split.get("val_size", 0.1))
    if test_size > 0:
        X_tmp, X_test, y_tmp, y_test = train_test_split(df[features], Y, test_size=test_size, random_state=seed)
    else:
        X_tmp, X_test, y_tmp, y_test = df[features], None, Y, None
    X_val = y_val = None
    if val_size > 0:
        X_tmp, X_val, y_tmp, y_val = train_test_split(X_tmp, y_tmp, test_size=val_size / (1 - test_size), random_state=seed)
    X_train, y_train = X_tmp, y_tmp
    sizes = {"train": len(X_train), "validation": 0 if X_val is None else len(X_val), "test": 0 if X_test is None else len(X_test)}

    run.progress(0.1, "Fitting preprocessing on the training split")
    pre = FeaturePipeline(steps, "regression").fit(X_train.reset_index(drop=True), None)
    Xtr = pre.transform(X_train.reset_index(drop=True))
    Xtr, ytr = apply_train_row_steps(Xtr, y_train.reset_index(drop=True), steps, "regression", seed)
    params = dict(cfg.get("params") or {})
    run.running(f"Training {ALGORITHMS[algorithm]['label']} on {len(targets)} targets")
    base = build_estimator(algorithm, params, seed)
    native = algorithm in NATIVE_MULTI
    est = base if native else MultiOutputRegressor(base)
    run.progress(0.6, "Fitting the model" if native else f"Fitting one model per target ({len(targets)})")
    est.fit(Xtr, ytr.to_numpy())

    metrics: dict = {}
    results: dict = {"split_sizes": sizes, "features_in": features, "features_out": list(Xtr.columns), "params": params,
                     "targets": targets, "multi_output": {"strategy": "native" if native else "one model per target"}}
    per: dict = {}
    for name, X, y in (("train", Xtr, ytr), ("val", X_val, y_val), ("test", X_test, y_test)):
        if X is None:
            continue
        Xp = X if name == "train" else pre.transform(X.reset_index(drop=True))
        yv = y.to_numpy()
        pred = np.asarray(est.predict(Xp)).reshape(len(yv), len(targets))
        metrics[f"{name}_r2"] = float(M.r2_score(yv, pred))
        metrics[f"{name}_mae"] = float(M.mean_absolute_error(yv, pred))
        metrics[f"{name}_rmse"] = float(np.sqrt(M.mean_squared_error(yv, pred)))
        if name in ("test", "val") and (name == "test" or X_test is None):
            for j, t in enumerate(targets):
                per[t] = {"r2": float(M.r2_score(yv[:, j], pred[:, j])), "mae": float(M.mean_absolute_error(yv[:, j], pred[:, j])),
                          "rmse": float(np.sqrt(M.mean_squared_error(yv[:, j], pred[:, j])))}
            idx = _sample_idx(len(yv), seed)
            results["pred_vs_actual_multi"] = {t: {"actual": yv[idx, j].tolist(), "predicted": pred[idx, j].tolist()} for j, t in enumerate(targets)}
    results["per_target"] = per

    run.progress(0.95, "Saving model")
    bundle = MultiTargetModel("regression", features, steps, pre, est, TargetEncoder(), targets)
    out = experiment_dir(run.exp)
    path_joblib = out / "model.joblib"
    joblib.dump(bundle, path_joblib, compress=3)
    run.artifact(path_joblib, ArtifactKind.model, "joblib", {"features": features, "target": targets, "task": "regression", "classes": None})
    run.complete(metrics, results)


def task_handler(experiment_id: str, task_id: str = "") -> None:
    from kerniq_api.runtime import run_training

    run_training(experiment_id, task_id, train)
