"""Turn a visual setup into a standalone Python script that does the same thing.

The script needs only the open-source libraries (pandas, scikit-learn and,
when used, xgboost / lightgbm / catboost / imbalanced-learn / optuna, or
PyTorch / Keras). It follows the same order as the Kerniq workers: row steps on
the whole table, then the split, then preprocessing fitted on the training
split only, then training-row steps, then the model. Pure string building, so
the API stays free of ML imports.
"""

from __future__ import annotations

import inspect
import json

from kerniq_api.catalog import ALGORITHMS, PREPROCESSING_STEPS, SUPERVISED
from kerniq_api.column_types import change_type


def _py(v) -> str:
    return repr(v)


def _cols_expr(p: dict, kind: str = "any") -> str:
    cols = p.get("columns") or []
    return f"pick(X_train, {_py(cols)}, {_py(kind)})"


def _ensemble_code(algorithm: str, kwargs: dict) -> str:
    """Members are built with their library defaults, the same as the worker does."""
    names = kwargs.pop("estimators", [])
    if isinstance(names, str):
        names = [n.strip() for n in names.split(",") if n.strip()]
    final = kwargs.pop("final_estimator", None)
    lines = ["# Ensemble members, each with its library defaults"]
    for n in dict.fromkeys([*names, *([final] if final else [])]):
        mod, c = ALGORITHMS[n]["cls"].split(":")
        lines.append(f"from {mod} import {c}")
    members = []
    for n in dict.fromkeys(names):
        c = ALGORITHMS[n]["cls"].split(":")[1]
        extra = ", probability=True" if n == "svm" else ", allow_writing_files=False, verbose=0" if c.startswith("CatBoost") else ""
        members.append(f"    ({_py(n)}, make({c}, SEED{extra})),")
    s = "\n".join(lines) + "\nparams = {\"estimators\": [\n" + "\n".join(members) + "\n]}\n"
    if final:
        s += f"params[\"final_estimator\"] = make({ALGORITHMS[final]['cls'].split(':')[1]}, SEED)\n"
    if "passthrough" in kwargs:
        kwargs["passthrough"] = str(kwargs["passthrough"]) in ("True", "true", "1")
    kwargs["n_jobs"] = 1
    return s + f"params.update({_py(kwargs)})\n"


def estimator_kwargs(algorithm: str, params: dict) -> dict:
    """The keyword arguments the worker passes to the estimator (same rules as build_estimator)."""
    out = {}
    for p in ALGORITHMS[algorithm]["params"]:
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
        out[p["name"]] = v
    if ALGORITHMS[algorithm]["cls"].startswith("catboost"):
        out.setdefault("allow_writing_files", False)
    return out


HELPERS = '''
def pick(X, columns, kind="any"):
    """The chosen columns that exist; none chosen means every numeric / categorical / any column."""
    cols = [c for c in columns if c in X.columns]
    if cols:
        return cols
    if kind == "numeric":
        return X.select_dtypes(include="number").columns.tolist()
    if kind == "categorical":
        return X.select_dtypes(exclude="number").columns.tolist()
    return X.columns.tolist()


def replace_columns(X, cols, est, as_str=False):
    """Swap `cols` for the transformer's output columns (one-hot, polynomial, TF-IDF, ...)."""
    data = X[cols].astype(str) if as_str else X[cols]
    out = pd.DataFrame(np.asarray(est.transform(data)), columns=list(est.get_feature_names_out(cols))).infer_objects()
    return pd.concat([X.drop(columns=cols).reset_index(drop=True), out], axis=1)


def outlier_bounds(X, method="iqr", factor=1.5, lower_pct=1.0, upper_pct=99.0):
    X = np.asarray(X, dtype=float)
    if method == "zscore":
        mu, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
        return mu - factor * sd, mu + factor * sd
    if method == "percentile":
        return np.nanpercentile(X, lower_pct, axis=0), np.nanpercentile(X, upper_pct, axis=0)
    q1, q3 = np.nanpercentile(X, 25, axis=0), np.nanpercentile(X, 75, axis=0)
    return q1 - factor * (q3 - q1), q3 + factor * (q3 - q1)


def make(Est, seed, **kw):
    if "random_state" in inspect.signature(Est.__init__).parameters and not {"random_state", "random_seed"} & kw.keys():
        kw["random_state"] = seed
    return Est(**kw)
'''


def _row_step(step: dict) -> str:
    kind, p = step["type"], step.get("params", {})
    label = PREPROCESSING_STEPS[kind]["label"]
    head = f"# {label}\n"
    if kind == "drop_duplicates":
        return head + "df = df.drop_duplicates().reset_index(drop=True)\n"
    if kind == "drop_columns":
        return head + f"df = df.drop(columns=[c for c in {_py(p.get('columns', []))} if c in df.columns])\n"
    if kind == "filter_rows" and p.get("query"):
        return head + f"df = df.query({_py(p['query'])}, engine=\"python\").reset_index(drop=True)\n"
    if kind == "change_type":
        return head + (f"df = change_type(df, {_py(p.get('columns') or [])}, to={_py(p.get('convert_to', 'number'))}, "
                       f"decimal_mark={_py(p.get('decimal_mark', 'dot'))}, date_order={_py(p.get('date_order', 'month_first'))}, "
                       f"if_invalid={_py(p.get('if_invalid', 'stop'))})\n")
    if kind == "drop_missing":
        limit = float(p.get("max_missing_pct", 0.0)) / 100
        cols = f"[c for c in {_py(p.get('columns') or [])} if c in df.columns] or df.columns.tolist()"
        if p.get("axis", "rows") == "columns":
            return head + f"cols = {cols}\ndf = df.drop(columns=[c for c in cols if df[c].isna().mean() > {limit!r}])\n"
        return head + f"cols = {cols}\ndf = df[df[cols].isna().mean(axis=1) <= {limit!r}].reset_index(drop=True)\n"
    if kind == "fill_forward":
        s = head
        if p.get("order_by"):
            s += f"df = df.sort_values({_py(p['order_by'])}, kind=\"stable\").reset_index(drop=True)\n"
        s += f"cols = [c for c in {_py(p.get('columns') or [])} if c in df.columns] or df.columns.tolist()\n"
        how = p.get("direction", "forward")
        if how == "interpolate":
            return s + "num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]\ndf[num] = df[num].interpolate(limit_direction=\"both\")\n"
        return s + f"df[cols] = df[cols].{'ffill' if how == 'forward' else 'bfill'}()\n"
    if kind == "datetime_features":
        parts = {"date": ["year", "month", "day", "dayofweek"], "date+time": ["year", "month", "day", "dayofweek", "hour", "minute"],
                 "all": ["year", "quarter", "month", "day", "dayofweek", "dayofyear", "hour", "minute", "second"]}[p.get("parts", "date")]
        cols = p.get("columns") or []
        s = head + (f"cols = [c for c in {_py(cols)} if c in df.columns]\n" if cols else
                    "cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]\n")
        s += f"for c in cols:\n    d = pd.to_datetime(df[c], errors=\"coerce\")\n    for part in {_py(parts)}:\n        df[f\"{{c}}_{{part}}\"] = getattr(d.dt, part)\n"
        s += "    df[f\"{c}_is_weekend\"] = (d.dt.dayofweek >= 5).astype(\"Int8\")\n"
        if p.get("drop_original", True):
            s += "    df = df.drop(columns=[c])\n"
        return s
    if kind == "create_feature" and p.get("name") and p.get("expression"):
        return head + f"df[{_py(p['name'])}] = df.eval({_py(p['expression'])}, engine=\"python\")\n"
    if kind == "join":
        left = (p.get("left_on") or "").strip()
        right = (p.get("right_on") or "").strip() or left
        fname = f"{p.get('_name') or 'other'}.csv"
        s = head + f"other = pd.read_csv({_py(fname)})  # export the other dataset next to this script\n"
        if p.get("how", "left") == "left":
            s += f"other = other.drop_duplicates(subset=[{_py(right)}], keep=\"first\")  # one match per key, so no rows are added\n"
        s += (f"df = df.merge(other, how={_py(p.get('how', 'left'))}, left_on={_py(left)}, right_on={_py(right)}, "
              f"suffixes=(\"\", {_py(p.get('suffix') or '_right')})).reset_index(drop=True)\n")
        if right != left:
            s += f"df = df.drop(columns=[{_py(right)}])\n"
        return s
    if kind == "group_aggregate":
        aggs: dict[str, list[str]] = {}
        for bit in str(p.get("aggregations") or "").split(","):
            col, _, fn = bit.strip().rpartition(":")
            if col.strip() and fn.strip():
                aggs.setdefault(col.strip(), []).append(fn.strip().lower())
        return (head + f"df = df.groupby({_py(p.get('group_by') or [])}, dropna=False, sort=True).agg({_py(aggs)})\n"
                "df.columns = [f\"{c}_{fn}\" for c, fn in df.columns]\ndf = df.reset_index()\n")
    if kind == "pivot":
        val = (p.get("values") or "").strip()
        return (head + f"df = df.pivot_table(index={_py(p.get('index') or [])}, columns={_py((p.get('columns_from') or '').strip())}, "
                f"values={_py(val)}, aggfunc={_py(p.get('aggfunc', 'mean'))}, dropna=False)\n"
                f"df.columns = [f\"{val}_{{c}}\" for c in df.columns]\ndf = df.reset_index()\n")
    if kind == "unpivot":
        return (head + f"df = df.melt(id_vars={_py(p.get('id_columns') or [])}, value_vars={_py(p.get('value_columns') or None)}, "
                f"var_name={_py(p.get('var_name') or 'variable')}, value_name={_py(p.get('value_name') or 'value')})\n")
    if kind == "text_clean":
        cols = p.get("columns") or []
        s = head + (f"cols = [c for c in {_py(cols)} if c in df.columns]\n" if cols else
                    "cols = df.select_dtypes(include=[\"object\", \"string\"]).columns.tolist()\n")
        s += "for c in cols:\n    s = df[c].astype(\"string\")\n"
        if p.get("pattern"):
            s += f"    s = s.str.replace({_py(p['pattern'])}, {_py(p.get('replacement') or '')}, regex=True)\n"
        if p.get("lowercase", True):
            s += "    s = s.str.lower()\n"
        if p.get("remove_punctuation"):
            s += "    s = s.str.replace(r\"[^\\w\\s]\", \" \", regex=True)\n"
        if p.get("remove_digits"):
            s += "    s = s.str.replace(r\"\\d+\", \" \", regex=True)\n"
        if p.get("collapse_spaces", True):
            s += "    s = s.str.replace(r\"\\s+\", \" \", regex=True)\n"
        if p.get("strip", True):
            s += "    s = s.str.strip()\n"
        return s + "    df[c] = s\n"
    if kind == "lag_features":
        def ints(t):
            return [int(b) for b in str(t or "").replace(";", ",").split(",") if b.strip().isdigit()]
        stats = {"mean": ["mean"], "mean+std": ["mean", "std"], "mean+std+min+max": ["mean", "std", "min", "max"]}[p.get("stats", "mean")]
        order, group = (p.get("order_by") or "").strip(), (p.get("group_by") or "").strip()
        cols = p.get("columns") or []
        s = head + "# Past values only: lags look back k rows and windows end at the previous row.\n"
        if order:
            s += f"df = df.sort_values({_py(order)}, kind=\"stable\").reset_index(drop=True)\n"
        s += (f"cols = [c for c in {_py(cols)} if c in df.columns]\n" if cols else
              "cols = df.select_dtypes(include=\"number\").columns.tolist()\n")
        s += "new = {}\nfor c in cols:\n"
        s += f"    s = df.groupby({_py(group)}, sort=False)[c]\n" if group else "    s = df[c]\n"
        s += f"    for k in {_py(ints(p.get('lags')))}:\n        new[f\"{{c}}_lag{{k}}\"] = s.shift(k)\n"
        s += "    prev = s.shift(1)\n"
        s += f"    for w in {_py(ints(p.get('windows')))}:\n"
        if group:
            s += f"        r = prev.groupby(df[{_py(group)}], sort=False).rolling(w, min_periods=1)\n"
            s += f"        for st in {_py(stats)}:\n            new[f\"{{c}}_roll{{w}}_{{st}}\"] = getattr(r, st)().reset_index(level=0, drop=True)\n"
        else:
            s += "        r = prev.rolling(w, min_periods=1)\n"
            s += f"        for st in {_py(stats)}:\n            new[f\"{{c}}_roll{{w}}_{{st}}\"] = getattr(r, st)()\n"
        return s + "df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)\n"
    if kind == "custom_python" and p.get("code"):
        return head + p["code"].rstrip() + "\n\n\ndf = transform(df.copy())\n"
    return ""


def _fit_step(step: dict, task: str) -> str:
    """Code that fits on X_train and applies to every split in SPLITS."""
    kind, p = step["type"], step.get("params", {})
    head = f"# {PREPROCESSING_STEPS[kind]['label']} (learned on the training rows only)\n"
    apply_num = "for name in SPLITS:\n    SPLITS[name][cols] = est.transform(SPLITS[name][cols])\n"
    if kind == "scale":
        cls = {"standard": "StandardScaler", "minmax": "MinMaxScaler", "robust": "RobustScaler", "maxabs": "MaxAbsScaler"}[p.get("method", "standard")]
        return head + f"cols = {_cols_expr(p, 'numeric')}\nest = {cls}().fit(X_train[cols])\n" + apply_num
    if kind == "log_transform":
        return head + (f"cols = {_cols_expr(p, 'numeric')}\nshift = np.where(X_train[cols].min() < 0, -X_train[cols].min(), 0.0)\n"
                       "for name in SPLITS:\n    SPLITS[name][cols] = np.log1p(SPLITS[name][cols].astype(float) + shift)\n")
    if kind == "clip_outliers":
        return head + (f"cols = {_cols_expr(p, 'numeric')}\nlow, high = outlier_bounds(X_train[cols], {_py(p.get('method', 'iqr'))}, "
                       f"{float(p.get('factor', 1.5))!r}, {float(p.get('lower_pct', 1.0))!r}, {float(p.get('upper_pct', 99.0))!r})\n"
                       "for name in SPLITS:\n    SPLITS[name][cols] = np.clip(SPLITS[name][cols].astype(float), low, high)\n")
    if kind == "normalize":
        return head + f"cols = {_cols_expr(p, 'numeric')}\nest = Normalizer(norm={_py(p.get('norm', 'l2'))}).fit(X_train[cols])\n" + apply_num
    if kind == "power_transform":
        method = p.get("method", "yeo-johnson")
        if method.startswith("quantile"):
            est = (f"QuantileTransformer(output_distribution={_py(method.split('-')[1])}, n_quantiles=min(1000, len(X_train)), "
                   "random_state=0)")
        else:
            est = f"PowerTransformer(method={_py(method)})"
        return head + f"cols = {_cols_expr(p, 'numeric')}\nest = {est}.fit(X_train[cols])\n" + apply_num
    if kind == "binning":
        strat = p.get("strategy", "quantile")
        qm = ', quantile_method="averaged_inverted_cdf"' if strat == "quantile" else ""
        return head + (f"cols = {_cols_expr(p, 'numeric')}\nest = KBinsDiscretizer({int(p.get('n_bins', 5))}, encode=\"ordinal\", "
                       f"strategy={_py(strat)}{qm}).fit(X_train[cols])\n") + apply_num
    if kind == "polynomial":
        return head + (f"cols = {_cols_expr(p, 'numeric')}\nest = PolynomialFeatures({int(p.get('degree', 2))}, "
                       f"interaction_only={bool(p.get('interaction_only', False))}, include_bias=False).fit(X_train[cols])\n"
                       "for name in SPLITS:\n    SPLITS[name] = replace_columns(SPLITS[name], cols, est)\nX_train = SPLITS[\"train\"]\n")
    if kind == "text_tfidf":
        return head + (f"cols = {_py(p.get('columns') or [])}\nfor c in cols:\n"
                       f"    vec = TfidfVectorizer(max_features={int(p.get('max_features', 500))}, ngram_range=(1, {int(p.get('ngram_max', 1))}), "
                       f"min_df={int(p.get('min_df', 1))}).fit(X_train[c].fillna(\"\").astype(str))\n"
                       "    for name in SPLITS:\n        X = SPLITS[name]\n"
                       "        words = pd.DataFrame(vec.transform(X[c].fillna(\"\").astype(str)).toarray(), "
                       "columns=[f\"{c}__{w}\" for w in vec.get_feature_names_out()])\n"
                       "        SPLITS[name] = pd.concat([X.drop(columns=[c]).reset_index(drop=True), words], axis=1)\nX_train = SPLITS[\"train\"]\n")
    if kind == "impute":
        strategy = p.get("strategy", "median")
        num = strategy in ("mean", "median", "knn", "iterative")
        ind = bool(p.get("add_indicator", False))
        s = head + f"cols = {_cols_expr(p, 'numeric' if num else 'any')}\ncols = [c for c in cols if X_train[c].isna().any()] or cols\n"
        if strategy == "knn":
            s += f"est = KNNImputer(n_neighbors={int(p.get('k', 5))}, add_indicator={ind})\n"
        elif strategy == "iterative":
            s += f"est = IterativeImputer(random_state=0, add_indicator={ind})\n"
        elif strategy == "constant":
            fill = p.get("fill_value", "")
            s += (f"fill = {_py(fill)}\nif all(pd.api.types.is_numeric_dtype(X_train[c]) for c in cols):\n    fill = float(fill or 0)\n"
                  f"est = SimpleImputer(strategy=\"constant\", fill_value=fill if fill != \"\" else \"missing\", add_indicator={ind})\n")
        else:
            s += f"est = SimpleImputer(strategy={_py(strategy)}, add_indicator={ind})\n"
        cast = "" if num else ".astype(object)"
        if strategy == "constant":
            cast_expr = "(lambda d: d if isinstance(est.fill_value, float) else d.astype(object))"
            s += f"prep = {cast_expr}\n"
        else:
            s += f"prep = lambda d: d{cast}\n"
        s += "est.fit(prep(X_train[cols]))\n"
        if ind:
            s += ("for name in SPLITS:\n    X = SPLITS[name]\n"
                  "    out = pd.DataFrame(np.asarray(est.transform(prep(X[cols]))), columns=list(est.get_feature_names_out(cols))).infer_objects()\n"
                  "    SPLITS[name] = pd.concat([X.drop(columns=cols).reset_index(drop=True), out], axis=1)\n")
        else:
            s += "for name in SPLITS:\n    SPLITS[name][cols] = est.transform(prep(SPLITS[name][cols]))\n    SPLITS[name] = SPLITS[name].infer_objects()\n"
        return s + "X_train = SPLITS[\"train\"]\n"
    if kind == "encode":
        method = p.get("method", "onehot")
        s = head + f"cols = {_cols_expr(p, 'categorical')}\n"
        if method == "frequency":
            return s + ("for c in cols:\n    share = X_train[c].astype(str).value_counts(normalize=True)\n"
                        "    for name in SPLITS:\n        SPLITS[name][c] = SPLITS[name][c].astype(str).map(share).fillna(0.0).astype(float)\n")
        if method == "target":
            return s + ("est = TargetEncoder(target_type=\"auto\", random_state=0).fit(X_train[cols].astype(str), y_train)\n"
                        "for name in SPLITS:\n    SPLITS[name] = replace_columns(SPLITS[name], cols, est, as_str=True)\nX_train = SPLITS[\"train\"]\n")
        if method == "onehot":
            drop = None if p.get("drop", "none") == "none" else p["drop"]
            unk = "infrequent_if_exist" if drop else "ignore"
            return s + (f"est = OneHotEncoder(handle_unknown={_py(unk)}, sparse_output=False, max_categories={int(p.get('max_categories', 50))}, "
                        f"drop={_py(drop)}).fit(X_train[cols].astype(str))\n"
                        "for name in SPLITS:\n    SPLITS[name] = replace_columns(SPLITS[name], cols, est, as_str=True)\nX_train = SPLITS[\"train\"]\n")
        return s + ("est = OrdinalEncoder(handle_unknown=\"use_encoded_value\", unknown_value=-1).fit(X_train[cols].astype(str))\n"
                    "for name in SPLITS:\n    SPLITS[name][cols] = est.transform(SPLITS[name][cols].astype(str))\n")
    if kind == "select_features":
        method, k, thr = p.get("method", "f_test"), int(p.get("k", 10)), float(p.get("threshold", 0.0))
        s = head + ("num = X_train.select_dtypes(include=\"number\")\nother = X_train.select_dtypes(exclude=\"number\").columns.tolist()\n"
                    f"filled = num.fillna(num.median())\nk = max(1, min({k}, num.shape[1]))\n")
        if method == "variance":
            s += f"keep = list(num.columns[VarianceThreshold({thr!r}).fit(filled).get_support()])\n"
        elif method == "correlation":
            s += (f"corr = filled.corr().abs().fillna(0)\nkeep = []\nfor c in num.columns:  # drop near-duplicates of a kept column\n"
                  f"    if all(corr.loc[c, k2] < {thr or 0.9!r} for k2 in keep):\n        keep.append(c)\n")
        else:
            cls = task == "classification"
            if method in ("f_test", "mutual_info", "chi2"):
                score = {"f_test": "f_classif" if cls else "f_regression", "chi2": "chi2",
                         "mutual_info": "mutual_info_classif" if cls else "mutual_info_regression"}[method]
                s += f"sel = SelectKBest({score}, k=k).fit(filled, y_train)\n"
            elif method == "rfe":
                model = "LogisticRegression(max_iter=1000)" if cls else "Lasso(alpha=0.01)"
                s += f"sel = RFE({model}, n_features_to_select=k).fit(filled, y_train)\n"
            elif method == "tree_importance":
                model = f"{'RandomForestClassifier' if cls else 'RandomForestRegressor'}(n_estimators=100, random_state=0, n_jobs=-1)"
                s += f"sel = SelectFromModel({model}, max_features=k, threshold=-np.inf).fit(filled, y_train)\n"
            else:
                model = 'LogisticRegression(l1_ratio=1.0, solver="liblinear", C=1.0)' if cls else "Lasso(alpha=0.01)"
                s += f"sel = SelectFromModel({model}, max_features=k).fit(filled, y_train)\n"
            s += "keep = list(num.columns[sel.get_support()])\n"
        return s + "for name in SPLITS:\n    SPLITS[name] = SPLITS[name][[c for c in keep + other if c in SPLITS[name].columns]]\nX_train = SPLITS[\"train\"]\n"
    return ""


def _train_row_step(step: dict, task: str) -> str:
    kind, p = step["type"], step.get("params", {})
    head = f"# {PREPROCESSING_STEPS[kind]['label']} (training rows only; validation and test stay as they are)\n"
    if kind == "remove_outliers":
        return head + (f"cols = {_cols_expr(p, 'numeric')}\nlow, high = outlier_bounds(X_train[cols], {_py(p.get('method', 'iqr'))}, "
                       f"{float(p.get('factor', 1.5))!r}, {float(p.get('lower_pct', 1.0))!r}, {float(p.get('upper_pct', 99.0))!r})\n"
                       "keep = ~((X_train[cols] < low) | (X_train[cols] > high)).any(axis=1)\n"
                       "X_train, y_train = X_train[keep].reset_index(drop=True), y_train[keep.values].reset_index(drop=True)\n")
    if kind == "smote" and task == "classification":
        method = p.get("method", "smote")
        k = f"min({int(p.get('k_neighbors', 5))}, int(y_train.value_counts().min()) - 1)"
        sampler = {
            "smote": "over_sampling.SMOTE(k_neighbors=k, random_state=SEED)",
            "borderline_smote": "over_sampling.BorderlineSMOTE(k_neighbors=k, random_state=SEED)",
            "adasyn": "over_sampling.ADASYN(n_neighbors=k, random_state=SEED)",
            "smote_tomek": "combine.SMOTETomek(smote=over_sampling.SMOTE(k_neighbors=k, random_state=SEED), random_state=SEED)",
            "random_over": "over_sampling.RandomOverSampler(random_state=SEED)",
            "random_under": "under_sampling.RandomUnderSampler(random_state=SEED)",
            "near_miss": "under_sampling.NearMiss(n_neighbors=max(1, k))",
        }[method]
        return head + (f"from imblearn import combine, over_sampling, under_sampling\n\nk = {k}\nXr, yr = {sampler}.fit_resample(X_train, y_train)\n"
                       "X_train, y_train = pd.DataFrame(Xr, columns=X_train.columns), pd.Series(yr, name=y_train.name)\n")
    return ""


def _cv_code(cv: dict, task: str, split_method: str) -> str:
    folds = max(2, int(cv.get("folds") or 3))
    strategy = cv.get("strategy", "auto")
    if split_method == "time" and strategy == "auto":
        strategy = "timeseries"
    cls = task == "classification"
    if strategy == "auto":
        strategy = "group" if split_method == "group" else "stratified" if cls else "kfold"
    return {
        "kfold": f"KFold({folds}, shuffle=True, random_state=SEED)",
        "stratified": f"StratifiedKFold({folds}, shuffle=True, random_state=SEED)",
        "repeated": f"{'RepeatedStratifiedKFold' if cls else 'RepeatedKFold'}(n_splits={folds}, n_repeats={int(cv.get('repeats') or 3)}, random_state=SEED)",
        "group": f"StratifiedGroupKFold({folds}, shuffle=True, random_state=SEED)" if cls else f"GroupKFold({folds})",
        "timeseries": f"TimeSeriesSplit({folds})",
    }[strategy]


# Regressors that fit several targets natively (the engine keeps the same list).
NATIVE_MULTI = {"linear_regression", "ridge", "lasso", "elastic_net", "random_forest_regressor", "extra_trees_regressor",
                "decision_tree_regressor", "knn_regressor", "mlp_regressor"}


def classic_script(cfg: dict, dataset_file: str = "data.csv", model: bool = True) -> str:
    """A runnable scikit-learn script for an experiment config (task, algorithm, params, preprocessing, split, cv, search).

    With model=False it stops after preprocessing and writes the prepared splits to CSV files."""
    task = cfg["task"]
    if task == "forecasting" and model:
        return forecast_script(cfg, dataset_file)
    algorithm = cfg.get("algorithm") if model else "kmeans"
    spec = ALGORITHMS[algorithm] if model else {"label": "Preprocessing pipeline", "cls": "sklearn.cluster:KMeans", "params": []}
    module, cls = spec["cls"].split(":")
    steps = cfg.get("preprocessing") or []
    split, cv, search = cfg.get("split") or {}, cfg.get("cv") or {}, cfg.get("search") or {}
    seed = int(cfg.get("seed", 42))
    supervised = task in SUPERVISED
    targets = cfg.get("targets") or []
    multi = task == "regression" and len(targets) >= 2
    target = targets if multi else cfg.get("target")
    kwargs = estimator_kwargs(algorithm, cfg.get("params") or {})
    method = split.get("method", "random")
    test_size = float(split.get("test_size", 0.2))
    val_size = float(split.get("val_size", 0.1)) if supervised else 0.0
    stages = {s["type"]: PREPROCESSING_STEPS[s["type"]]["stage"] for s in steps}

    out = [(f'"""{spec["label"]}{f" ({task})" if model else ""}, generated by Kerniq.\n\nRun it with:  python {"train_sklearn.py" if model else "prepare_data.py"} path/to/data.csv\n'
           'Same order as the Kerniq worker: row steps, split, preprocessing fitted on the training\n'
           'rows only, training-row steps (outliers, resampling), then the model.\n"""\n')]
    out.append("import inspect\nimport sys\n\nimport numpy as np\nimport pandas as pd\nfrom sklearn import metrics as M\n"
               "from sklearn.experimental import enable_iterative_imputer  # noqa: F401\n"
               "from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor\n"
               "from sklearn.feature_extraction.text import TfidfVectorizer\n"
               "from sklearn.feature_selection import (\n    RFE, SelectFromModel, SelectKBest, VarianceThreshold, chi2, f_classif, f_regression,\n"
               "    mutual_info_classif, mutual_info_regression,\n)\n"
               "from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer\nfrom sklearn.linear_model import Lasso, LogisticRegression\n"
               "from sklearn.model_selection import (\n    GroupKFold, GroupShuffleSplit, KFold, RepeatedKFold, RepeatedStratifiedKFold,\n"
               "    StratifiedGroupKFold, StratifiedKFold, TimeSeriesSplit, cross_val_score, train_test_split,\n)\n"
               "from sklearn.preprocessing import (\n    KBinsDiscretizer, LabelEncoder, MaxAbsScaler, MinMaxScaler, Normalizer, OneHotEncoder,\n"
               "    OrdinalEncoder, PolynomialFeatures, PowerTransformer, QuantileTransformer, RobustScaler, StandardScaler, TargetEncoder,\n)\n"
               + (f"from {module} import {cls}\n" if model else ""))
    out.append(f"\nSEED = {seed}\nTARGET = {_py(target)}\nDATA = sys.argv[1] if len(sys.argv) > 1 else {_py(dataset_file)}\n")
    out.append(HELPERS)
    if "change_type" in stages:
        out.append("\n\n" + inspect.getsource(change_type))
    out.append("\n# ---------------------------------------------------------------- load and row steps (whole table)\n")
    out.append("np.random.seed(SEED)\ndf = pd.read_parquet(DATA) if DATA.endswith(\".parquet\") else pd.read_csv(DATA, sep=\"\\t\" if DATA.endswith(\".tsv\") else \",\")\n")
    for s in steps:
        if stages[s["type"]] == "rows":
            out.append("\n" + _row_step(s))
    feats = cfg.get("features") or []
    op = "not in" if multi else "!="
    feat_expr = f"[c for c in {_py(feats)} if c {op} TARGET and c in df.columns]" if feats else f"[c for c in df.columns if c {op} TARGET]"
    if multi:
        out.append("\ndf = df.dropna(subset=TARGET).reset_index(drop=True)  # rows need every target\n")
    elif supervised:
        out.append("\ndf = df[df[TARGET].notna()].reset_index(drop=True)\n")
    out.append(f"features = {feat_expr}\nX_all = df[features]\n")
    if task == "classification":
        out.append("label_encoder = None\ny_all = df[TARGET]\nif y_all.dtype.kind not in \"biu\":\n"
                   "    label_encoder = LabelEncoder().fit(y_all.astype(str))\n"
                   "    y_all = pd.Series(label_encoder.transform(y_all.astype(str)), name=TARGET)\n")
    elif multi:
        out.append("y_all = df[TARGET].apply(pd.to_numeric, errors=\"raise\").astype(float)\n")
    elif task == "regression":
        out.append("y_all = pd.to_numeric(df[TARGET], errors=\"raise\")\n")
    else:
        out.append("y_all = None\n")

    out.append("\n# ---------------------------------------------------------------- split before anything learns from the data\n")
    if supervised and test_size > 0:
        if method == "group":
            out.append(f"groups_all = df[{_py(split.get('group_by'))}].astype(str).reset_index(drop=True)\n")
        if method == "time":
            oc = split.get("order_by")
            out.append(f"key = df[{_py(oc)}] if pd.api.types.is_numeric_dtype(df[{_py(oc)}]) else "
                       f"pd.to_datetime(df[{_py(oc)}], errors=\"coerce\").fillna(pd.Timestamp.min)\n"
                       "order = np.argsort(key.to_numpy(), kind=\"stable\")\n"
                       "X_all, y_all = X_all.iloc[order].reset_index(drop=True), y_all.iloc[order].reset_index(drop=True)\n")
            out.append("\n\ndef cut(X, y, frac, groups=None):  # the most recent rows go to the later split\n"
                       "    n = len(X) - int(round(len(X) * frac))\n    return X.iloc[:n], X.iloc[n:], y.iloc[:n], y.iloc[n:], None\n\n\n")
            out.append(f"X_tmp, X_test, y_tmp, y_test, _ = cut(X_all, y_all, {test_size!r})\n")
        elif method == "group":
            out.append("\n\ndef cut(X, y, frac, groups):  # rows of one group stay on one side\n"
                       "    tr, te = next(GroupShuffleSplit(1, test_size=frac, random_state=SEED).split(X, y, groups))\n"
                       "    return X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te], groups.iloc[tr]\n\n\n")
            out.append(f"X_tmp, X_test, y_tmp, y_test, g_tmp = cut(X_all, y_all, {test_size!r}, groups_all)\n")
        else:
            strat = task == "classification" and split.get("stratify", True)
            out.append(f"stratify = y_all if {strat} and y_all.value_counts().min() >= 2 else None\n"
                       f"X_tmp, X_test, y_tmp, y_test = train_test_split(X_all, y_all, test_size={test_size!r}, random_state=SEED, stratify=stratify)\n")
        if val_size > 0:
            frac = f"{val_size!r} / (1 - {test_size!r})"
            if method == "time":
                out.append(f"X_train, X_val, y_train, y_val, _ = cut(X_tmp, y_tmp, {frac})\n")
            elif method == "group":
                out.append(f"X_train, X_val, y_train, y_val, g_train = cut(X_tmp, y_tmp, {frac}, g_tmp)\n")
            else:
                out.append("strat2 = y_tmp if stratify is not None and y_tmp.value_counts().min() >= 2 else None\n"
                           f"X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size={frac}, random_state=SEED, stratify=strat2)\n")
        else:
            out.append("X_train, y_train, X_val, y_val = X_tmp, y_tmp, None, None\n")
            if method == "group":
                out.append("g_train = g_tmp\n")
        out.append("y_train = y_train.reset_index(drop=True)\n")
    else:
        out.append("X_train, y_train, X_val, y_val, X_test, y_test = X_all, y_all, None, None, None, None\n")
        if method == "group" and supervised:
            out.append(f"g_train = df[{_py(split.get('group_by'))}].astype(str).reset_index(drop=True)\n")
    out.append("SPLITS = {name: X.reset_index(drop=True).copy() for name, X in "
               "{\"train\": X_train, \"val\": X_val, \"test\": X_test}.items() if X is not None}\nX_train = SPLITS[\"train\"]\n")

    out.append("\n# ---------------------------------------------------------------- preprocessing\n")
    for s in steps:
        if stages[s["type"]] == "fit":
            code = _fit_step(s, task)
            if code:
                out.append("\n" + code)
    out.append("\n# Anything still text becomes ordinal codes, and remaining gaps get the training median\n"
               "left = X_train.select_dtypes(exclude=\"number\").columns.tolist()\nif left:\n"
               "    est = OrdinalEncoder(handle_unknown=\"use_encoded_value\", unknown_value=-1, encoded_missing_value=-1).fit(X_train[left].astype(str))\n"
               "    for name in SPLITS:\n        SPLITS[name][left] = est.transform(SPLITS[name][left].astype(str))\n"
               "num = SPLITS[\"train\"].select_dtypes(include=\"number\").columns.tolist()\n"
               "if SPLITS[\"train\"][num].isna().any().any():\n"
               "    est = SimpleImputer(strategy=\"median\", keep_empty_features=True).fit(SPLITS[\"train\"][num])\n"
               "    for name in SPLITS:\n        SPLITS[name][num] = est.transform(SPLITS[name][num])\n"
               "X_train, X_val, X_test = SPLITS[\"train\"], SPLITS.get(\"val\"), SPLITS.get(\"test\")\n")
    for s in steps:
        if stages[s["type"]] == "train_rows":
            code = _train_row_step(s, task)
            if code:
                out.append("\n" + code)

    if not model:
        out.append("\n# ---------------------------------------------------------------- save the prepared data\n"
                   "for name, X in ((\"train\", X_train), (\"val\", X_val), (\"test\", X_test)):\n    if X is None:\n        continue\n"
                   "    y = {\"train\": y_train, \"val\": y_val, \"test\": y_test}[name]\n"
                   + ("    out = pd.concat([X.reset_index(drop=True), y.reset_index(drop=True)], axis=1)\n" if multi else
                      "    out = X.assign(**{TARGET: np.asarray(y)}) if y is not None and TARGET else X\n") +
                   "    out.to_csv(f\"prepared_{name}.csv\", index=False)\n    print(name, out.shape)\n")
        return "".join(out)
    out.append("\n# ---------------------------------------------------------------- model\n")
    if model and spec.get("ensemble"):
        out.append(_ensemble_code(algorithm, kwargs))
    else:
        out.append(f"params = {_py(kwargs)}\n")
    has_groups = method == "group" and supervised
    groups = "g_train.reset_index(drop=True) if len(g_train) == len(X_train) else None" if has_groups else "None"
    if supervised and (search.get("method", "none") != "none" or int(cv.get("folds") or 0) >= 2):
        scoring = search.get("metric") or cv.get("metric") or {"classification": "f1_weighted", "regression": "neg_root_mean_squared_error"}[task]
        out.append(f"groups = {groups}\ncv = {_cv_code(cv, task, method)}\nscoring = {_py(scoring)}\n")
    if supervised and search.get("method", "none") != "none":
        pspec = {p["name"]: p for p in spec["params"]}
        space = search.get("space") or {}
        n_trials = int(search.get("n_trials", 20))
        if search["method"] in ("grid", "random"):
            grid = {}
            for name, values in space.items():
                if isinstance(values, dict):
                    lo, hi = float(values["min"]), float(values["max"])
                    log = bool(pspec[name].get("log"))
                    pts = [lo * (hi / lo) ** (i / 4) for i in range(5)] if log and lo > 0 else [lo + (hi - lo) * i / 4 for i in range(5)]
                    values = sorted({round(v) for v in pts}) if pspec[name]["type"] == "int" else [float(v) for v in pts]
                grid[name] = values
            Search = "GridSearchCV" if search["method"] == "grid" else "RandomizedSearchCV"
            extra = f", n_iter={n_trials}, random_state=SEED" if search["method"] == "random" else ""
            out.append(f"\nfrom sklearn.model_selection import {Search}\n\n"
                       f"search = {Search}(make({cls}, SEED, **params), {_py(grid)}, scoring=scoring, cv=cv, n_jobs=1{extra})\n"
                       "search.fit(X_train, y_train, groups=groups)\nparams.update(search.best_params_)\n"
                       "print(\"best\", scoring, round(search.best_score_, 4), search.best_params_)\n")
        else:
            lines = []
            for name, rng in space.items():
                p = pspec[name]
                if isinstance(rng, list):
                    lines.append(f"    p[{_py(name)}] = trial.suggest_categorical({_py(name)}, {_py(rng)})")
                elif p["type"] == "int":
                    lines.append(f"    p[{_py(name)}] = trial.suggest_int({_py(name)}, {int(rng['min'])}, {int(rng['max'])}, log={bool(p.get('log'))})")
                else:
                    lines.append(f"    p[{_py(name)}] = trial.suggest_float({_py(name)}, {float(rng['min'])!r}, {float(rng['max'])!r}, log={bool(p.get('log'))})")
            out.append("\nimport optuna\n\n\ndef objective(trial):\n    p = dict(params)\n" + "\n".join(lines) +
                       f"\n    return cross_val_score(make({cls}, SEED, **p), X_train, y_train, scoring=scoring, cv=cv, groups=groups).mean()\n\n\n"
                       "study = optuna.create_study(direction=\"maximize\", sampler=optuna.samplers.TPESampler(seed=SEED))\n"
                       f"study.optimize(objective, n_trials={n_trials})\nparams.update(study.best_params)\n"
                       "print(\"best\", scoring, round(study.best_value, 4), study.best_params)\n")
    if supervised and int(cv.get("folds") or 0) >= 2:
        out.append(f"\nscores = cross_val_score(make({cls}, SEED, **params), X_train, y_train, cv=cv, scoring=scoring, groups=groups)\n"
                   "print(f\"cv {scoring}: {scores.mean():.4f} ± {scores.std():.4f}\")\n")
    out.append(f"\nmodel = make({cls}, SEED, **params)\n")
    if multi and algorithm not in NATIVE_MULTI:
        out.append("from sklearn.multioutput import MultiOutputRegressor\n\nmodel = MultiOutputRegressor(model)  # one model per target\n")
    if task in SUPERVISED:
        out.append("model.fit(X_train, y_train)\n")
    elif task == "clustering":
        out.append("labels = model.fit_predict(X_train)\nprint(\"clusters:\", len(set(labels) - {-1}), \"noise points:\", int((labels == -1).sum()))\n"
                   "if 2 <= len(set(labels) - {-1}) < len(X_train):\n    print(\"silhouette:\", round(M.silhouette_score(X_train, labels), 4))\n")
    elif task == "dimensionality_reduction":
        out.append("embedding = model.fit_transform(X_train)\nprint(\"embedding shape:\", embedding.shape)\n"
                   "if hasattr(model, \"explained_variance_ratio_\"):\n    print(\"explained variance:\", model.explained_variance_ratio_.sum().round(4))\n")
    else:
        out.append("model.fit(X_train)\npred = model.predict(X_train)\nprint(\"anomalies:\", int((pred == -1).sum()), \"of\", len(pred))\n")

    if task == "classification":
        out.append("\n# ---------------------------------------------------------------- evaluation\n"
                   "for name, X, y in ((\"train\", X_train, y_train), (\"val\", X_val, y_val), (\"test\", X_test, y_test)):\n"
                   "    if X is None:\n        continue\n    pred = model.predict(X)\n"
                   "    print(f\"{name}: accuracy {M.accuracy_score(y, pred):.4f}  f1 {M.f1_score(y, pred, average='weighted', zero_division=0):.4f}  "
                   "balanced accuracy {M.balanced_accuracy_score(y, pred):.4f}\")\n")
    elif task == "regression":
        out.append("\n# ---------------------------------------------------------------- evaluation\n"
                   "for name, X, y in ((\"train\", X_train, y_train), (\"val\", X_val, y_val), (\"test\", X_test, y_test)):\n"
                   "    if X is None:\n        continue\n    pred = model.predict(X)\n"
                   "    print(f\"{name}: rmse {np.sqrt(M.mean_squared_error(y, pred)):.4f}  mae {M.mean_absolute_error(y, pred):.4f}  r2 {M.r2_score(y, pred):.4f}\")\n")
    return "".join(out)


_FC_MODELS = {
    "seasonal_naive": '''
def fit_forecast(y, h):
    m = SEASON if len(y) > SEASON else 1
    last = y.to_numpy()[-m:]
    resid = y.to_numpy()[m:] - y.to_numpy()[:-m]
    sd = np.std(resid, ddof=1) if len(resid) > 1 else 0.0
    k = np.arange(h)
    mean = last[k % m]
    half = stats.norm.ppf(0.5 + LEVEL / 2) * sd * np.sqrt(k // m + 1)
    return mean, mean - half, mean + half
''',
    "ets": '''
from statsmodels.tsa.exponential_smoothing.ets import ETSModel


def fit_forecast(y, h):
    trend = None if PARAMS.get("trend", "add") == "none" else PARAMS.get("trend", "add")
    seasonal = None if PARAMS.get("seasonal", "add") == "none" else PARAMS.get("seasonal", "add")
    if SEASON <= 1 or len(y) < 2 * SEASON + 2:
        seasonal = None
    res = ETSModel(y.reset_index(drop=True), error="add", trend=trend, damped_trend=bool(PARAMS.get("damped", True)) and trend is not None,
                   seasonal=seasonal, seasonal_periods=SEASON if seasonal else None).fit(disp=False)
    n = res.nobs
    pr = res.get_prediction(start=n, end=n + h - 1).summary_frame(alpha=1 - LEVEL)
    return pr["mean"].to_numpy(), pr["pi_lower"].to_numpy(), pr["pi_upper"].to_numpy()
''',
    "arima": '''
from statsmodels.tsa.arima.model import ARIMA


def fit_forecast(y, h):
    g = lambda k, d: int(PARAMS.get(k, d))  # noqa: E731
    seasonal = (g("P", 0), g("D", 0), g("Q", 0), SEASON) if SEASON > 1 and (g("P", 0) or g("D", 0) or g("Q", 0)) else (0, 0, 0, 0)
    res = ARIMA(y.reset_index(drop=True), order=(g("p", 1), g("d", 1), g("q", 1)), seasonal_order=seasonal).fit()
    f = res.get_forecast(h)
    ci = np.asarray(f.conf_int(alpha=1 - LEVEL))
    return np.asarray(f.predicted_mean), ci[:, 0], ci[:, 1]
''',
    "lag_gbm": '''
from sklearn.ensemble import HistGradientBoostingRegressor

LAGS = int(PARAMS.get("lags", 12))


def features(hist, when):
    row = [hist[-k] for k in range(1, LAGS + 1)]
    row.append(hist[-SEASON] if SEASON > 1 and len(hist) >= SEASON else hist[-1])
    row.append(float(np.mean(hist[-min(len(hist), max(SEASON, 3)):])))
    return [*row, when.month, when.day_of_week, when.hour, when.day_of_year]


def fit_model(y):
    v, start = y.to_numpy(), max(LAGS, SEASON)
    X = [features(v[:t], y.index[t]) for t in range(start, len(v))]
    return HistGradientBoostingRegressor(max_iter=int(PARAMS.get("max_iter", 300)), learning_rate=float(PARAMS.get("learning_rate", 0.05)),
                                         random_state=SEED).fit(X, v[start:])


def recursive(model, y, h):
    hist = list(y.to_numpy())
    out = []
    for d in pd.date_range(y.index[-1], periods=h + 1, freq=FREQ)[1:]:
        p = float(model.predict([features(np.asarray(hist), d)])[0])
        out.append(p)
        hist.append(p)
    return np.asarray(out)


def fit_forecast(y, h):
    mean = recursive(fit_model(y), y, h)
    # Interval: the model's own multi-step errors on the last fifth of this series, fitted on the part before it.
    cal = max(4, len(y) // 5)
    try:
        err = np.abs(recursive(fit_model(y.iloc[:-cal]), y.iloc[:-cal], cal) - y.to_numpy()[-cal:])
    except ValueError:
        return mean, mean * np.nan, mean * np.nan
    half = np.array([np.quantile(err[:min(k + 1, len(err))], LEVEL) for k in range(h)])
    return mean, mean - half, mean + half
''',
}


def forecast_script(cfg: dict, dataset_file: str = "data.csv") -> str:
    """A standalone script that repeats a forecasting run: same series, holdout, model and intervals."""
    algorithm = cfg["algorithm"]
    fc = cfg.get("forecast") or {}
    freq = fc.get("frequency") or None
    season = fc.get("season_length")
    agg = fc.get("aggregate", "sum")
    reader = "pd.read_parquet" if dataset_file.endswith(".parquet") else "pd.read_csv"
    head = f'''"""KERNIQ forecasting run: {ALGORITHMS[algorithm]['label']}.

Generated from the run's settings. Needs pandas, numpy, scipy, scikit-learn and statsmodels.
"""
import numpy as np
import pandas as pd
from scipy import stats

DATA = {dataset_file!r}
DATE, TARGET = {fc.get("date_column")!r}, {cfg.get("target")!r}
HORIZON, LEVEL, SEED = {int(fc.get("horizon", 12))}, {float(fc.get("interval", 0.9))}, {int(cfg.get("seed", 42))}
PARAMS = {_py(cfg.get("params") or {})}
SEASON_DEFAULT = {{"h": 24, "D": 7, "W": 52, "MS": 12, "QS": 4, "YS": 1}}

df = {reader}(DATA)
'''
    prep = f'''
dates = pd.to_datetime(df[DATE], errors="coerce", utc=True).dt.tz_localize(None)
values = pd.to_numeric(df[TARGET], errors="coerce")
ok = dates.notna() & values.notna()
raw = pd.Series(values[ok].to_numpy(dtype=float), index=pd.DatetimeIndex(dates[ok]))


def infer_freq(idx):
    """The calendar step between rows, rounded to the nearest common one (as KERNIQ does)."""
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
        if g == "H" or g.endswith("H"):
            return "h"
    days = pd.Series(idx).diff().median() / pd.Timedelta(days=1)
    for alias, d in (("h", 1 / 24), ("D", 1), ("W", 7), ("MS", 30.4), ("QS", 91.3), ("YS", 365.25)):
        if days <= d * 1.5:
            return alias
    return "YS"


FREQ = {freq!r} or infer_freq(raw.index.sort_values().unique())
y = raw.resample(FREQ).agg({agg!r})
{"counts = pd.Series(1, index=raw.index).resample(FREQ).sum()" + chr(10) + "y[counts == 0] = np.nan  # empty periods are interpolated, not zero" if agg == "sum" else ""}
y = y.interpolate(method="time").bfill().ffill().astype(float)
SEASON = {int(season) if season else "SEASON_DEFAULT[FREQ]"}
'''
    tail = '''

def scores(actual, pred, train, m):
    err = actual - pred
    out = {"mae": np.mean(np.abs(err)), "rmse": np.sqrt(np.mean(err ** 2))}
    m = m if len(train) > m else 1
    scale = np.mean(np.abs(train[m:] - train[:-m]))
    if scale > 0:
        out["mase"] = out["mae"] / scale
    return {k: float(v) for k, v in out.items()}


train, test = y.iloc[:-HORIZON], y.iloc[-HORIZON:]
mean, lo, hi = fit_forecast(train, HORIZON)
print("Holdout of the last", HORIZON, "periods:", scores(test.to_numpy(), mean, train.to_numpy(), SEASON))
print("Interval coverage:", float(np.mean((test.to_numpy() >= lo) & (test.to_numpy() <= hi))))

mean, lo, hi = fit_forecast(y, HORIZON)
future = pd.date_range(y.index[-1], periods=HORIZON + 1, freq=FREQ)[1:]
out = pd.DataFrame({"date": future, "forecast": mean, "lower": lo, "upper": hi})
out.to_csv("forecast.csv", index=False)
print(out)
'''
    return head + prep + _FC_MODELS[algorithm] + tail


def config_json(cfg: dict) -> str:
    return json.dumps(cfg, indent=2)

