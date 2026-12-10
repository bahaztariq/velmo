"""Preprocessing pipelines that cannot leak test data into training.

Steps run in three stages (see kerniq_api.catalog.PREPROCESSING_STEPS):
  rows        stateless, applied to the whole dataset before the split
              (drop columns, filter rows, create features, custom Python)
  fit         learned on the training split only, then applied unchanged to
              validation and test (imputers, encoders, scalers, feature selection)
  train_rows  change only the training rows (outlier removal, SMOTE)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import (
    LabelEncoder,
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

from kerniq_api.catalog import PREPROCESSING_STEPS


def _cols(df: pd.DataFrame, step: dict, numeric_only: bool = False, categorical_only: bool = False) -> list[str]:
    cols = [c for c in (step.get("params", {}).get("columns") or []) if c in df.columns]
    if not cols:  # empty means "all applicable columns"
        if numeric_only:
            cols = df.select_dtypes(include="number").columns.tolist()
        elif categorical_only:
            cols = df.select_dtypes(exclude="number").columns.tolist()
        else:
            cols = df.columns.tolist()
    return cols


# ------------------------------------------------------------------ stage: rows

def apply_row_steps(df: pd.DataFrame, steps: list[dict]) -> pd.DataFrame:
    for step in steps:
        kind, p = step["type"], step.get("params", {})
        if PREPROCESSING_STEPS[kind]["stage"] != "rows":
            continue
        if kind == "drop_duplicates":
            df = df.drop_duplicates().reset_index(drop=True)
        elif kind == "drop_columns":
            df = df.drop(columns=[c for c in p.get("columns", []) if c in df.columns])
        elif kind == "filter_rows" and p.get("query"):
            df = df.query(p["query"], engine="python").reset_index(drop=True)
        elif kind == "create_feature" and p.get("name") and p.get("expression"):
            df[p["name"]] = df.eval(p["expression"], engine="python")
        elif kind == "custom_python" and p.get("code"):
            scope: dict = {"pd": pd, "np": np}
            exec(compile(p["code"], "<custom step>", "exec"), scope)  # noqa: S102 - runs inside the isolated worker
            if "transform" not in scope:
                raise ValueError("Custom Python step must define transform(df)")
            df = scope["transform"](df.copy())
            if not isinstance(df, pd.DataFrame):
                raise ValueError("transform(df) must return a pandas DataFrame")
    return df


# ------------------------------------------------------------------ stage: fit

def outlier_bounds(X, method: str = "iqr", factor: float = 1.5, lower_pct: float = 1.0, upper_pct: float = 99.0):
    """Per-column (low, high) limits. IQR: Tukey fences, factor × IQR. Z-score: mean ± factor × std. Percentile: the given percentiles."""
    X = np.asarray(X, dtype=float)
    if method == "zscore":
        mu, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
        return mu - factor * sd, mu + factor * sd
    if method == "percentile":
        return np.nanpercentile(X, lower_pct, axis=0), np.nanpercentile(X, upper_pct, axis=0)
    if method != "iqr":
        raise ValueError(f"Unknown outlier method {method!r}")
    q1, q3 = np.nanpercentile(X, 25, axis=0), np.nanpercentile(X, 75, axis=0)
    return q1 - factor * (q3 - q1), q3 + factor * (q3 - q1)


class _IQRClipper(BaseEstimator, TransformerMixin):
    """Caps values at limits learned on the training rows (IQR, z-score or percentile)."""

    def __init__(self, factor=1.5, method="iqr", lower_pct=1.0, upper_pct=99.0):
        self.factor, self.method, self.lower_pct, self.upper_pct = factor, method, lower_pct, upper_pct

    def fit(self, X, y=None):
        self.low_, self.high_ = outlier_bounds(X, self.method, self.factor, self.lower_pct, self.upper_pct)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


class _Log1p(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.shift_ = np.where(np.nanmin(X, axis=0) < 0, -np.nanmin(X, axis=0), 0.0)
        return self

    def transform(self, X):
        return np.log1p(np.asarray(X, dtype=float) + self.shift_)


class FeaturePipeline(BaseEstimator, TransformerMixin):
    """Applies the 'fit' stage steps to DataFrames, column by column.

    Fitted only on training data. Stored inside the exported model so that
    predictions on raw inputs go through exactly the same transformations.
    """

    def __init__(self, steps: list[dict], task: str | None = None):
        self.steps = steps
        self.task = task

    def fit(self, X: pd.DataFrame, y=None):
        self.fitted_ = []
        self.input_columns_ = list(X.columns)
        X = X.copy()
        for step in self.steps:
            kind, p = step["type"], step.get("params", {})
            if PREPROCESSING_STEPS[kind]["stage"] != "fit":
                continue
            fitted = self._fit_step(kind, p, X, y, step)
            if fitted is None:
                continue
            self.fitted_.append(fitted)
            X = self._apply(fitted, X)
        # Anything still non-numeric would break most estimators: encode it ordinally.
        leftover = X.select_dtypes(exclude="number").columns.tolist()
        if leftover:
            enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
            enc.fit(X[leftover].astype(str))
            fitted = ("ordinal", leftover, enc)
            self.fitted_.append(fitted)
            X = self._apply(fitted, X)
        # Most estimators reject NaN: fill any numeric gaps left with the training median.
        num = X.select_dtypes(include="number").columns.tolist()
        if num and X[num].isna().any().any():
            fitted = ("numeric", num, SimpleImputer(strategy="median", keep_empty_features=True).fit(X[num]))
            self.fitted_.append(fitted)
            X = self._apply(fitted, X)
        self.output_columns_ = list(X.columns)
        return self

    def _fit_step(self, kind, p, X, y, step):
        if kind == "impute":
            strategy = p.get("strategy", "median")
            num = strategy in ("mean", "median", "knn")
            cols = _cols(X, step, numeric_only=num)
            cols = [c for c in cols if X[c].isna().any()] or cols
            if not cols:
                return None
            if strategy == "knn":
                imp = KNNImputer(n_neighbors=int(p.get("k", 5)))
            else:
                imp = SimpleImputer(strategy=strategy)
            data = X[cols] if num else X[cols].astype(object)
            return ("impute", cols, imp.fit(data))
        if kind == "encode":
            cols = _cols(X, step, categorical_only=True)
            if not cols:
                return None
            method = p.get("method", "onehot")
            data = X[cols].astype(str)
            if method == "onehot":
                enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=50)
            else:
                enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            return (method if method == "onehot" else "ordinal", cols, enc.fit(data))
        if kind == "scale":
            cols = _cols(X, step, numeric_only=True)
            scaler = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler, "maxabs": MaxAbsScaler}[p.get("method", "standard")]()
            return ("numeric", cols, scaler.fit(X[cols])) if cols else None
        if kind == "log_transform":
            cols = _cols(X, step, numeric_only=True)
            return ("numeric", cols, _Log1p().fit(X[cols])) if cols else None
        if kind == "clip_outliers":
            cols = _cols(X, step, numeric_only=True)
            clip = _IQRClipper(float(p.get("factor", 1.5)), p.get("method", "iqr"), float(p.get("lower_pct", 1.0)), float(p.get("upper_pct", 99.0)))
            return ("numeric", cols, clip.fit(X[cols])) if cols else None
        if kind == "normalize":
            cols = _cols(X, step, numeric_only=True)
            if cols and X[cols].isna().any().any():
                raise ValueError("Normalize rows can't handle missing values. Add Fill missing values before it.")
            return ("numeric", cols, Normalizer(norm=p.get("norm", "l2")).fit(X[cols])) if cols else None
        if kind == "power_transform":
            cols = _cols(X, step, numeric_only=True)
            if not cols:
                return None
            method = p.get("method", "yeo-johnson")
            if method == "box-cox" and (X[cols] <= 0).any().any():
                raise ValueError("Box-Cox needs strictly positive values. Use Yeo-Johnson for zeros or negatives.")
            if method.startswith("quantile"):
                est = QuantileTransformer(output_distribution=method.split("-")[1], n_quantiles=min(1000, len(X)), random_state=0)
            else:
                est = PowerTransformer(method=method)
            return ("numeric", cols, est.fit(X[cols]))
        if kind == "select_features":
            if y is None or self.task not in ("classification", "regression"):
                return None
            num = X.select_dtypes(include="number")
            k = min(int(p.get("k", 10)), num.shape[1])
            score = f_classif if self.task == "classification" else f_regression
            sel = SelectKBest(score, k=k).fit(num.fillna(0), y)
            keep = list(num.columns[sel.get_support()]) + X.select_dtypes(exclude="number").columns.tolist()
            return ("select", keep, None)
        return None

    @staticmethod
    def _apply(fitted, X: pd.DataFrame) -> pd.DataFrame:
        kind, cols, est = fitted
        X = X.copy()
        if kind == "select":
            return X[[c for c in cols if c in X.columns]]
        if kind == "onehot":
            arr = est.transform(X[cols].astype(str))
            names = est.get_feature_names_out(cols)
            X = X.drop(columns=cols)
            return pd.concat([X.reset_index(drop=True), pd.DataFrame(arr, columns=names)], axis=1)
        if kind == "ordinal":
            X[cols] = est.transform(X[cols].astype(str))
            return X
        if kind == "impute":
            data = X[cols] if est.__class__ is KNNImputer or getattr(est, "strategy", "") in ("mean", "median") else X[cols].astype(object)
            X[cols] = est.transform(data)
            return X.infer_objects()
        X[cols] = est.transform(X[cols])
        return X

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.reindex(columns=self.input_columns_)
        for fitted in self.fitted_:
            X = self._apply(fitted, X)
        return X.reindex(columns=self.output_columns_)


# ------------------------------------------------------------------ stage: train_rows

def apply_train_row_steps(X: pd.DataFrame, y: pd.Series | None, steps: list[dict], task: str, seed: int):
    for step in steps:
        kind, p = step["type"], step.get("params", {})
        if PREPROCESSING_STEPS[kind]["stage"] != "train_rows":
            continue
        if kind == "remove_outliers":
            cols = [c for c in _cols(X, step, numeric_only=True) if c in X.columns]
            if not cols:
                continue
            low, high = outlier_bounds(X[cols], p.get("method", "iqr"), float(p.get("factor", 1.5)),
                                       float(p.get("lower_pct", 1.0)), float(p.get("upper_pct", 99.0)))
            mask = ~((X[cols] < low) | (X[cols] > high)).any(axis=1)
            X = X[mask].reset_index(drop=True)
            y = y[mask.values].reset_index(drop=True) if y is not None else None
        elif kind == "smote":
            if task != "classification" or y is None:
                continue
            from imblearn.over_sampling import SMOTE

            k = min(int(p.get("k_neighbors", 5)), int(y.value_counts().min()) - 1)
            if k < 1:
                raise ValueError("SMOTE needs at least 2 rows in every class")
            Xr, yr = SMOTE(k_neighbors=k, random_state=seed).fit_resample(X, y)
            X, y = pd.DataFrame(Xr, columns=X.columns), pd.Series(yr, name=y.name)
    return X, y


class TargetEncoder:
    """Encodes string class labels to integers (and back) for classifiers that need it."""

    def __init__(self):
        self.le = None

    def fit_transform(self, y: pd.Series) -> pd.Series:
        if y.dtype.kind in "biu":
            return y
        self.le = LabelEncoder().fit(y.astype(str))
        return pd.Series(self.le.transform(y.astype(str)), name=y.name)

    def transform(self, y: pd.Series) -> pd.Series:
        if self.le is None:
            return y
        known = set(self.le.classes_)
        return pd.Series([self.le.transform([v])[0] if v in known else -1 for v in y.astype(str)], name=y.name)

    @property
    def classes(self):
        return None if self.le is None else [str(c) for c in self.le.classes_]
