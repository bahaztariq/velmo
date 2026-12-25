"""Preprocessing pipelines that cannot leak test data into training.

Steps run in three stages (see velmo_api.catalog.PREPROCESSING_STEPS):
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
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 - registers IterativeImputer
from sklearn.feature_selection import (
    RFE,
    SelectFromModel,
    SelectKBest,
    VarianceThreshold,
    chi2,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.preprocessing import (
    KBinsDiscretizer,
    LabelEncoder,
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)
from sklearn.preprocessing import (
    TargetEncoder as SkTargetEncoder,
)

from velmo_api.catalog import AGGREGATIONS, PREPROCESSING_STEPS
from velmo_api.column_types import change_type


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

def _ints(text, what: str) -> list[int]:
    out = []
    for bit in str(text or "").replace(";", ",").split(","):
        bit = bit.strip()
        if not bit:
            continue
        if not bit.isdigit() or int(bit) < 1:
            raise ValueError(f"{what} must be whole numbers above 0, separated by commas (got {bit!r})")
        out.append(int(bit))
    return out


def parse_aggregations(text: str, columns) -> dict[str, list[str]]:
    """'amount:sum, amount:mean, id:count' -> {'amount': ['sum', 'mean'], 'id': ['count']}."""
    out: dict[str, list[str]] = {}
    for bit in str(text or "").split(","):
        bit = bit.strip()
        if not bit:
            continue
        col, _, fn = bit.rpartition(":")
        col, fn = col.strip(), fn.strip().lower()
        if not col or fn not in AGGREGATIONS:
            raise ValueError(f"Write each aggregation as column:function, with a function from {', '.join(AGGREGATIONS)} (got {bit!r})")
        if col not in columns:
            raise ValueError(f"Column {col!r} isn't in the data")
        out.setdefault(col, []).append(fn)
    if not out:
        raise ValueError("Add at least one aggregation, e.g. amount:sum")
    return out


def join_table(df: pd.DataFrame, other: pd.DataFrame, p: dict) -> pd.DataFrame:
    left = (p.get("left_on") or "").strip()
    right = (p.get("right_on") or "").strip() or left
    if left not in df.columns:
        raise ValueError(f"Key column {left!r} isn't in this dataset")
    if right not in other.columns:
        raise ValueError(f"Key column {right!r} isn't in the other dataset")
    if other[right].duplicated().any() and p.get("how", "left") == "left":
        # A left join on a key that repeats on the right would add rows; keep the first match so row counts stay put.
        other = other.drop_duplicates(subset=[right], keep="first")
    out = df.merge(other, how=p.get("how", "left"), left_on=left, right_on=right, suffixes=("", p.get("suffix") or "_right"))
    if right != left and right in out.columns:
        out = out.drop(columns=[right])
    return out.reset_index(drop=True)


def lag_features(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Past values only: lag k is the value k rows earlier, and rolling windows end at the previous row,
    so no feature ever sees the row it describes (no leakage from the current target)."""
    cols = [c for c in (p.get("columns") or []) if c in df.columns] or df.select_dtypes(include="number").columns.tolist()
    order = (p.get("order_by") or "").strip()
    group = (p.get("group_by") or "").strip()
    if order:
        if order not in df.columns:
            raise ValueError(f"Time column {order!r} isn't in the data")
        key = pd.to_datetime(df[order], errors="coerce") if not pd.api.types.is_numeric_dtype(df[order]) else df[order]
        df = df.assign(_kq_order=key).sort_values("_kq_order", kind="stable").drop(columns="_kq_order").reset_index(drop=True)
    if group and group not in df.columns:
        raise ValueError(f"Series column {group!r} isn't in the data")
    lags, windows = _ints(p.get("lags"), "Lags"), _ints(p.get("windows"), "Windows")
    if not lags and not windows:
        raise ValueError("Give at least one lag or window")
    stats = {"mean": ["mean"], "mean+std": ["mean", "std"], "mean+std+min+max": ["mean", "std", "min", "max"]}[p.get("stats", "mean")]
    new = {}
    for c in cols:
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        s = df.groupby(group, sort=False)[c] if group else df[c]
        for k in lags:
            new[f"{c}_lag{k}"] = s.shift(k)
        prev = s.shift(1)
        for w in windows:
            r = (prev.groupby(df[group], sort=False) if group else prev).rolling(w, min_periods=1)
            for st in stats:
                v = getattr(r, st)()
                new[f"{c}_roll{w}_{st}"] = v.reset_index(level=0, drop=True) if group else v
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def clean_text(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    import re

    cols = [c for c in (p.get("columns") or []) if c in df.columns] or df.select_dtypes(include=["object", "string"]).columns.tolist()
    pattern = p.get("pattern") or ""
    if pattern:
        try:
            re.compile(pattern)
        except re.error as e:
            raise ValueError(f"The pattern isn't a valid regular expression: {e}") from None
    for c in cols:
        s = df[c].astype("string")
        if pattern:
            s = s.str.replace(pattern, p.get("replacement") or "", regex=True)
        if p.get("lowercase", True):
            s = s.str.lower()
        if p.get("remove_punctuation"):
            s = s.str.replace(r"[^\w\s]", " ", regex=True)
        if p.get("remove_digits"):
            s = s.str.replace(r"\d+", " ", regex=True)
        if p.get("collapse_spaces", True):
            s = s.str.replace(r"\s+", " ", regex=True)
        if p.get("strip", True):
            s = s.str.strip()
        df[c] = s
    return df


def load_tables(steps: list[dict]) -> dict:
    """Read the datasets that join steps name (paths were filled in and checked by the API)."""
    from pathlib import Path

    from velmo_classic.data import load_frame

    out = {}
    for st in steps or []:
        p = st.get("params") or {}
        if st.get("type") == "join" and p.get("_path") and str(p.get("dataset")) not in out:
            out[str(p["dataset"])] = load_frame(Path(p["_path"]), p.get("_format", "csv"))
    return out


def apply_row_steps(df: pd.DataFrame, steps: list[dict], tables: dict | None = None) -> pd.DataFrame:
    """tables: other datasets used by join steps, keyed by dataset id (loaded by the caller)."""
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
        elif kind == "change_type":
            df = change_type(df, p.get("columns") or [], to=p.get("convert_to", "number"), decimal_mark=p.get("decimal_mark", "dot"),
                             date_order=p.get("date_order", "month_first"), if_invalid=p.get("if_invalid", "stop"))
        elif kind == "drop_missing":
            cols = [c for c in (p.get("columns") or []) if c in df.columns] or df.columns.tolist()
            limit = float(p.get("max_missing_pct", 0.0)) / 100
            if p.get("axis", "rows") == "columns":
                df = df.drop(columns=[c for c in cols if df[c].isna().mean() > limit])
            else:
                df = df[df[cols].isna().mean(axis=1) <= limit].reset_index(drop=True)
        elif kind == "fill_forward":
            if p.get("order_by") and p["order_by"] in df.columns:
                df = df.sort_values(p["order_by"], kind="stable").reset_index(drop=True)
            cols = [c for c in (p.get("columns") or []) if c in df.columns] or df.columns.tolist()
            how = p.get("direction", "forward")
            if how == "interpolate":
                num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
                df[num] = df[num].interpolate(limit_direction="both")
            else:
                df[cols] = df[cols].ffill() if how == "forward" else df[cols].bfill()
        elif kind == "datetime_features":
            cols = [c for c in (p.get("columns") or []) if c in df.columns]
            if not cols:  # empty: every column that already is, or parses as, a date
                cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
            parts = {"date": ["year", "month", "day", "dayofweek"], "date+time": ["year", "month", "day", "dayofweek", "hour", "minute"],
                     "all": ["year", "quarter", "month", "day", "dayofweek", "dayofyear", "hour", "minute", "second"]}[p.get("parts", "date")]
            for c in cols:
                d = pd.to_datetime(df[c], errors="coerce")
                if d.notna().sum() == 0:
                    raise ValueError(f"Column {c!r} has no values that read as dates")
                for part in parts:
                    df[f"{c}_{part}"] = getattr(d.dt, part)
                df[f"{c}_is_weekend"] = (d.dt.dayofweek >= 5).astype("Int8")
                if p.get("drop_original", True):
                    df = df.drop(columns=[c])
        elif kind == "create_feature" and p.get("name") and p.get("expression"):
            df[p["name"]] = df.eval(p["expression"], engine="python")
        elif kind == "join":
            key = str(p.get("dataset") or "")
            other = (tables or {}).get(key)
            if other is None and p.get("_path"):
                other = load_tables([step]).get(key)
            if other is None:
                raise ValueError("Choose the dataset to join")
            df = join_table(df, other, p)
        elif kind == "group_aggregate":
            groups = [c for c in (p.get("group_by") or []) if c in df.columns]
            if not groups:
                raise ValueError("Choose the columns to group by")
            aggs = parse_aggregations(p.get("aggregations", ""), df.columns)
            out = df.groupby(groups, dropna=False, sort=True).agg(aggs)
            out.columns = [f"{c}_{fn}" for c, fn in out.columns]
            df = out.reset_index()
        elif kind == "pivot":
            index = [c for c in (p.get("index") or []) if c in df.columns]
            col, val = (p.get("columns_from") or "").strip(), (p.get("values") or "").strip()
            for name, c in (("columns from", col), ("values", val)):
                if c not in df.columns:
                    raise ValueError(f"The {name} column {c!r} isn't in the data")
            if not index:
                raise ValueError("Choose the index columns that identify each row")
            if df[col].nunique() > 500:
                raise ValueError(f"{col!r} has {df[col].nunique()} distinct values; pivoting would make too many columns (limit 500)")
            out = df.pivot_table(index=index, columns=col, values=val, aggfunc=p.get("aggfunc", "mean"), dropna=False)
            out.columns = [f"{val}_{c}" for c in out.columns]
            df = out.reset_index()
        elif kind == "unpivot":
            ids = [c for c in (p.get("id_columns") or []) if c in df.columns]
            vals = [c for c in (p.get("value_columns") or []) if c in df.columns and c not in ids] or None
            df = df.melt(id_vars=ids, value_vars=vals, var_name=p.get("var_name") or "variable", value_name=p.get("value_name") or "value")
        elif kind == "text_clean":
            df = clean_text(df, p)
        elif kind == "lag_features":
            df = lag_features(df, p)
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


class _FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replaces each category by its share of the training rows (unseen categories get 0)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X).astype(str)
        self.maps_ = {c: X[c].value_counts(normalize=True).to_dict() for c in X.columns}
        return self

    def transform(self, X):
        X = pd.DataFrame(X).astype(str)
        return np.column_stack([X[c].map(self.maps_[c]).fillna(0.0).to_numpy(float) for c in X.columns])


class _Tfidf(BaseEstimator, TransformerMixin):
    """TF-IDF per text column, with column-prefixed feature names."""

    def __init__(self, max_features=500, ngram_max=1, min_df=1):
        self.max_features, self.ngram_max, self.min_df = max_features, ngram_max, min_df

    def fit(self, X, y=None):
        from sklearn.feature_extraction.text import TfidfVectorizer

        X = pd.DataFrame(X)
        self.cols_ = list(X.columns)
        self.vecs_ = [TfidfVectorizer(max_features=self.max_features, ngram_range=(1, self.ngram_max), min_df=self.min_df)
                      .fit(X[c].fillna("").astype(str)) for c in self.cols_]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return np.hstack([v.transform(X[c].fillna("").astype(str)).toarray() for c, v in zip(self.cols_, self.vecs_, strict=True)])

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}__{t}" for c, v in zip(self.cols_, self.vecs_, strict=True) for t in v.get_feature_names_out()])


class FeaturePipeline(BaseEstimator, TransformerMixin):
    """Applies the 'fit' stage steps to DataFrames, column by column.

    Fitted only on training data. Stored inside the exported model so that
    predictions on raw inputs go through exactly the same transformations.
    """

    def __init__(self, steps: list[dict], task: str | None = None, model_ready: bool = True):
        self.steps = steps
        self.task = task
        self.model_ready = model_ready  # False: only the given steps, leaving other text and gaps as they are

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
        if not self.model_ready:
            self.output_columns_ = list(X.columns)
            return self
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
            num = strategy in ("mean", "median", "knn", "iterative")
            cols = _cols(X, step, numeric_only=num)
            cols = [c for c in cols if X[c].isna().any()] or cols
            if not cols:
                return None
            indicator = bool(p.get("add_indicator", False))
            if strategy == "knn":
                imp = KNNImputer(n_neighbors=int(p.get("k", 5)), add_indicator=indicator)
            elif strategy == "iterative":
                imp = IterativeImputer(random_state=0, add_indicator=indicator)
            elif strategy == "constant":
                fill = p.get("fill_value", "")
                if all(pd.api.types.is_numeric_dtype(X[c]) for c in cols):
                    try:
                        fill = float(fill or 0)
                    except ValueError:
                        raise ValueError(f"Fill value {fill!r} isn't a number, and these columns are numeric") from None
                imp = SimpleImputer(strategy="constant", fill_value=fill if fill != "" else "missing", add_indicator=indicator)
            else:
                imp = SimpleImputer(strategy=strategy, add_indicator=indicator)
            data = X[cols] if num or (strategy == "constant" and isinstance(imp.fill_value, float)) else X[cols].astype(object)
            imp.fit(data)
            return ("expand" if indicator else "impute", cols, imp)
        if kind == "encode":
            cols = _cols(X, step, categorical_only=True)
            if not cols:
                return None
            method = p.get("method", "onehot")
            data = X[cols].astype(str)
            if method == "frequency":
                return ("numeric_str", cols, _FrequencyEncoder().fit(data))
            if method == "target":
                if y is None or self.task not in ("classification", "regression"):
                    raise ValueError("Target encoding needs a classification or regression target")
                enc = SkTargetEncoder(target_type="auto", random_state=0).fit(data, y)
                return ("expand_str", cols, enc)
            if method == "onehot":
                drop = None if p.get("drop", "none") == "none" else p["drop"]
                enc = OneHotEncoder(handle_unknown="infrequent_if_exist" if drop else "ignore", sparse_output=False,
                                    max_categories=int(p.get("max_categories", 50)), drop=drop)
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
        if kind == "polynomial":
            cols = _cols(X, step, numeric_only=True)
            if not cols:
                return None
            if X[cols].isna().any().any():
                raise ValueError("Polynomial features can't handle missing values. Add Fill missing values before it.")
            pf = PolynomialFeatures(int(p.get("degree", 2)), interaction_only=bool(p.get("interaction_only", False)), include_bias=False)
            return ("expand", cols, pf.fit(X[cols]))
        if kind == "binning":
            cols = _cols(X, step, numeric_only=True)
            if cols and X[cols].isna().any().any():
                raise ValueError("Binning can't handle missing values. Add Fill missing values before it.")
            kb = KBinsDiscretizer(int(p.get("n_bins", 5)), encode="ordinal", strategy=p.get("strategy", "quantile"),
                                  quantile_method="averaged_inverted_cdf" if p.get("strategy", "quantile") == "quantile" else "warn")
            return ("numeric", cols, kb.fit(X[cols])) if cols else None
        if kind == "text_tfidf":
            cols = [c for c in (p.get("columns") or []) if c in X.columns]
            if not cols:
                raise ValueError("Choose the text columns to turn into TF-IDF features")
            tf = _Tfidf(int(p.get("max_features", 500)), int(p.get("ngram_max", 1)), int(p.get("min_df", 1)))
            return ("expand", cols, tf.fit(X[cols]))
        if kind == "select_features":
            num = X.select_dtypes(include="number")
            other = X.select_dtypes(exclude="number").columns.tolist()
            if num.shape[1] == 0:
                return None
            method = p.get("method", "f_test")
            k = max(1, min(int(p.get("k", 10)), num.shape[1]))
            thr = float(p.get("threshold", 0.0))
            filled = num.fillna(num.median())
            if method == "variance":
                keep = list(num.columns[VarianceThreshold(thr).fit(filled).get_support()])
            elif method == "correlation":
                corr = filled.corr().abs().fillna(0)
                limit = thr or 0.9
                keep = []
                for c in num.columns:  # keep a column unless it is near-duplicate of one already kept
                    if all(corr.loc[c, k2] < limit for k2 in keep):
                        keep.append(c)
            else:
                if y is None or self.task not in ("classification", "regression"):
                    return None
                cls = self.task == "classification"
                if method in ("f_test", "mutual_info", "chi2"):
                    if method == "chi2" and not cls:
                        raise ValueError("Chi-squared selection needs a classification target")
                    if method == "chi2" and (filled < 0).any().any():
                        raise ValueError("Chi-squared selection needs non-negative features. Scale with min-max first.")
                    score = {"f_test": f_classif if cls else f_regression, "chi2": chi2,
                             "mutual_info": mutual_info_classif if cls else mutual_info_regression}[method]
                    sel = SelectKBest(score, k=k).fit(filled, y)
                else:
                    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
                    from sklearn.linear_model import Lasso, LogisticRegression

                    if method == "tree_importance":
                        model = (RandomForestClassifier if cls else RandomForestRegressor)(n_estimators=100, random_state=0, n_jobs=-1)
                    elif cls:
                        model = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=1.0)
                    else:
                        model = Lasso(alpha=0.01)
                    if method == "rfe":
                        sel = RFE(LogisticRegression(max_iter=1000) if cls else Lasso(alpha=0.01), n_features_to_select=k).fit(filled, y)
                    else:
                        sel = SelectFromModel(model, max_features=k, threshold=-np.inf if method == "tree_importance" else None).fit(filled, y)
                keep = list(num.columns[sel.get_support()])
            return ("select", keep + other, None)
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
        if kind in ("expand", "expand_str"):
            data = X[cols].astype(str) if kind == "expand_str" else X[cols]
            if isinstance(est, SimpleImputer) and not np.issubdtype(np.asarray(est.statistics_).dtype, np.number):
                data = X[cols].astype(object)  # categorical imputer with a missing-indicator
            arr = est.transform(data)
            names = [f"{c}" for c in est.get_feature_names_out(cols)]
            X = X.drop(columns=cols)
            new = pd.DataFrame(np.asarray(arr), columns=names).infer_objects()
            return pd.concat([X.reset_index(drop=True), new], axis=1)
        if kind == "numeric_str":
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
            from imblearn import combine, over_sampling, under_sampling

            method = p.get("method", "smote")
            k = min(int(p.get("k_neighbors", 5)), int(y.value_counts().min()) - 1)
            if method in ("smote", "borderline_smote", "adasyn", "smote_tomek") and k < 1:
                raise ValueError("SMOTE-style balancing needs at least 2 rows in every class")
            sampler = {
                "smote": lambda k=k: over_sampling.SMOTE(k_neighbors=k, random_state=seed),
                "borderline_smote": lambda k=k: over_sampling.BorderlineSMOTE(k_neighbors=k, random_state=seed),
                "adasyn": lambda k=k: over_sampling.ADASYN(n_neighbors=k, random_state=seed),
                "smote_tomek": lambda k=k: combine.SMOTETomek(smote=over_sampling.SMOTE(k_neighbors=k, random_state=seed), random_state=seed),
                "random_over": lambda k=k: over_sampling.RandomOverSampler(random_state=seed),
                "random_under": lambda k=k: under_sampling.RandomUnderSampler(random_state=seed),
                "near_miss": lambda k=k: under_sampling.NearMiss(n_neighbors=max(1, k)),
            }[method]()
            Xr, yr = sampler.fit_resample(X, y)
            X, y = pd.DataFrame(Xr, columns=X.columns), pd.Series(yr, name=y.name)
    return X, y


# ------------------------------------------------------------------ cleaned data

def clean_frame(df: pd.DataFrame, steps: list[dict], target: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """The table these steps produce, for previews and for saving it as a dataset.

    Only the given steps change the data: text and gaps that no step handles stay as they are. Steps that
    learn from the data learn from every row here, and the target is never scaled or encoded.
    Returns the table and the labels of steps left out: balancing classes invents or repeats rows, which
    would end up on both sides of a later train/test split.
    """
    df = apply_row_steps(df, steps, load_tables(steps)).reset_index(drop=True)
    if target and target not in df.columns:
        raise ValueError(f"Target column {target!r} isn't in the data after these steps")
    y = df[target] if target else None
    X = df.drop(columns=[target]) if target else df
    task = None
    if y is not None:
        numeric = pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
        task = "regression" if numeric and y.nunique() > 20 else "classification"
    known = slice(None) if y is None else y.notna().to_numpy()  # rows without a target can't teach target-based steps
    pipe = FeaturePipeline(steps, task, model_ready=False).fit(X[known].reset_index(drop=True), None if y is None else y[known].reset_index(drop=True))
    X = pipe.transform(X)
    X, y = apply_train_row_steps(X, y, [s for s in steps if s["type"] == "remove_outliers"], task or "", 0)
    if y is not None:
        X[target] = y.to_numpy() if y.dtype == object else y.array
    return X, [PREPROCESSING_STEPS[s["type"]]["label"] for s in steps if s["type"] == "smote"]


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
