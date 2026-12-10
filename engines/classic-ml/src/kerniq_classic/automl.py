"""AutoML for classic ML: recommend preprocessing from the data, cross-validate candidate algorithms on the
training split only, and hand the winner to the normal training path.

No leakage: preprocessing is re-fitted inside every fold on that fold's training rows, and the test split
is never touched while choosing. The test split scores only the chosen model, once, afterwards.
"""

from __future__ import annotations

import importlib.util
import time

import numpy as np
import pandas as pd
from sklearn.metrics import get_scorer

from kerniq_api.catalog import ALGORITHMS, AUTOML_CANDIDATES
from kerniq_api.runtime import Run

CANDIDATES = AUTOML_CANDIDATES
SLOW_ON_BIG = {"svm", "svr", "knn", "knn_regressor"}  # skipped above 20k training rows unless asked for


def recommend(df: pd.DataFrame, features: list[str], task: str) -> tuple[list[dict], list[str]]:
    """Preprocessing steps suited to these columns, and the reasons, in plain words."""
    X = df[features]
    steps: list[dict] = []
    why: list[str] = []
    numeric = X.select_dtypes(include="number").columns.tolist()
    other = [c for c in features if c not in numeric]
    n = max(len(X), 1)
    ids = [c for c in other if X[c].nunique(dropna=True) > 0.9 * n and n > 50]
    if ids:
        steps.append({"type": "drop_columns", "params": {"columns": ids}})
        why.append(f"Dropped {', '.join(ids)}: almost every value is unique, so they look like ids or free text")
        other = [c for c in other if c not in ids]
    if X[numeric].isna().any().any():
        steps.append({"type": "impute", "params": {"columns": [], "strategy": "median", "add_indicator": True}})
        why.append("Filled missing numbers with the column median, with a flag column marking where values were missing")
    cat_missing = [c for c in other if X[c].isna().any()]
    if cat_missing:
        steps.append({"type": "impute", "params": {"columns": cat_missing, "strategy": "most_frequent"}})
        why.append(f"Filled missing categories in {', '.join(cat_missing)} with the most frequent one")
    low = [c for c in other if X[c].nunique(dropna=True) <= 20]
    high = [c for c in other if c not in low]
    if low:
        steps.append({"type": "encode", "params": {"columns": low, "method": "onehot", "max_categories": 20, "drop": "none"}})
        why.append(f"One-hot encoded {len(low)} categorical column(s) with up to 20 values")
    if high:
        steps.append({"type": "encode", "params": {"columns": high, "method": "frequency"}})
        why.append(f"Frequency-encoded {', '.join(high)}: too many categories for one-hot")
    if numeric:
        skewed = [c for c in numeric if X[c].nunique() > 10 and abs(float(X[c].skew(skipna=True) or 0)) > 2]
        if skewed:
            steps.append({"type": "clip_outliers", "params": {"columns": skewed, "method": "iqr", "factor": 3.0}})
            why.append(f"Clipped extreme outliers (beyond 3 × IQR) in skewed columns {', '.join(skewed)}")
        steps.append({"type": "scale", "params": {"columns": [], "method": "standard"}})
        why.append("Standardized numeric columns (linear models, SVMs and KNN need it; trees don't mind)")
    return steps, why


def _available(algorithm: str) -> bool:
    lib = ALGORITHMS[algorithm]["cls"].split(":")[0].split(".")[0]
    return importlib.util.find_spec(lib) is not None


def candidates(task: str, cfg: dict, n_rows: int) -> list[str]:
    chosen = cfg.get("algorithms") or [a for a in CANDIDATES[task] if not (a in SLOW_ON_BIG and n_rows > 20_000)]
    bad = [a for a in chosen if a not in ALGORITHMS or ALGORITHMS[a]["task"] != task]
    if bad:
        raise ValueError(f"{', '.join(bad)} can't be used for {task}")
    return [a for a in chosen if _available(a)]


def select(run: Run, cfg: dict, X: pd.DataFrame, y: pd.Series, groups, task: str, seed: int, steps: list[dict], cv, scoring: str,
           build_estimator, preprocessor, train_rows) -> tuple[str, dict]:
    """Cross-validate every candidate on the training rows; return the best algorithm and the leaderboard."""
    auto = cfg.get("automl") or {}
    budget = float(auto.get("time_budget_s", 600))
    algos = candidates(task, auto, len(X))
    if not algos:
        raise ValueError("No candidate algorithm is installed in this worker")
    scorer = get_scorer(scoring)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    splits = list(cv.split(X, y, groups))
    board, started = [], time.monotonic()
    for i, algo in enumerate(algos):
        if time.monotonic() - started > budget and board:
            board.append({"algorithm": algo, "label": ALGORITHMS[algo]["label"], "status": "skipped", "reason": "time budget used up"})
            continue
        run.progress(0.1 + 0.6 * i / len(algos), f"AutoML: trying {ALGORITHMS[algo]['label']} ({i + 1} of {len(algos)})")
        t0 = time.monotonic()
        try:
            scores = []
            for tr, va in splits:
                pre = preprocessor(steps, task).fit(X.iloc[tr].reset_index(drop=True), y.iloc[tr].reset_index(drop=True))
                Xtr, ytr = train_rows(pre.transform(X.iloc[tr].reset_index(drop=True)), y.iloc[tr].reset_index(drop=True), steps, task, seed)
                est = build_estimator(algo, {}, seed).fit(Xtr, ytr)
                scores.append(float(scorer(est, pre.transform(X.iloc[va].reset_index(drop=True)), y.iloc[va].reset_index(drop=True))))
            entry = {"algorithm": algo, "label": ALGORITHMS[algo]["label"], "status": "ok", "mean": float(np.mean(scores)),
                     "std": float(np.std(scores)), "folds": scores, "seconds": round(time.monotonic() - t0, 2)}
            run.log("automl_score", i, entry["mean"])
        except Exception as exc:  # noqa: BLE001 - one failing candidate shouldn't stop the others; it's reported
            entry = {"algorithm": algo, "label": ALGORITHMS[algo]["label"], "status": "failed", "reason": f"{type(exc).__name__}: {exc}"[:300]}
        board.append(entry)
    ok = sorted((b for b in board if b["status"] == "ok"), key=lambda b: b["mean"], reverse=True)
    if not ok:
        raise ValueError("Every AutoML candidate failed: " + "; ".join(f"{b['label']}: {b.get('reason')}" for b in board))
    for rank, b in enumerate(ok, 1):
        b["rank"] = rank
    return ok[0]["algorithm"], {"metric": scoring, "folds": len(splits), "best": ok[0]["algorithm"], "best_label": ok[0]["label"],
                                "leaderboard": ok + [b for b in board if b["status"] != "ok"], "budget_s": budget,
                                "note": "Scores are cross-validation on the training split only. The test split scored only the winner."}
