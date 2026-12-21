"""Exploratory data analysis on a bounded sample, with PyArrow and NumPy only.

Every result says whether it came from a sample and how many rows it used, so charts
never imply they cover the full dataset when they don't.
"""

from __future__ import annotations

import itertools
from collections import Counter, OrderedDict
from pathlib import Path
from statistics import NormalDist
from threading import Lock

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from kerniq_api.models import DatasetFormat
from kerniq_api.profiling import iter_batches

SAMPLE_ROWS = 50_000
SCAN_ROWS = 500_000
MAX_POINTS = 2_000

_cache: OrderedDict[str, tuple[pa.Table, int, bool]] = OrderedDict()
_lock = Lock()


def load_sample(path: Path, fmt: DatasetFormat, seed: int = 0) -> tuple[pa.Table, int, bool]:
    """Return (sample table, rows scanned, sampled?). Cached per file."""
    key = f"{path}:{path.stat().st_mtime_ns}"
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    batches, rows, truncated = [], 0, False
    for b in iter_batches(path, fmt):
        batches.append(b)
        rows += b.num_rows
        if rows >= SCAN_ROWS:
            truncated = True
            break
    table = pa.Table.from_batches(batches) if batches else pa.table({})
    sampled = truncated
    if table.num_rows > SAMPLE_ROWS:
        idx = np.sort(np.random.default_rng(seed).choice(table.num_rows, SAMPLE_ROWS, replace=False))
        table = table.take(pa.array(idx))
        sampled = True
    result = (table, rows, sampled)
    with _lock:
        _cache[key] = result
        while len(_cache) > 8:
            _cache.popitem(last=False)
    return result


def is_numeric(col: pa.ChunkedArray) -> bool:
    t = col.type
    return pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_boolean(t)


def numeric(col: pa.ChunkedArray) -> np.ndarray:
    if pa.types.is_boolean(col.type):
        col = pc.cast(col, pa.int8())
    return col.to_numpy(zero_copy_only=False).astype(float)


def _f(v) -> float | None:
    v = float(v)
    return v if np.isfinite(v) else None


def column(table: pa.Table, name: str) -> pa.ChunkedArray:
    if name not in table.column_names:
        raise KeyError(name)
    return table.column(name)


def summary(table: pa.Table) -> list[dict]:
    out = []
    n = table.num_rows
    for name in table.column_names:
        col = table.column(name)
        info = {"name": name, "type": str(col.type), "missing": col.null_count,
                "missing_pct": col.null_count / n if n else 0.0}
        if is_numeric(col):
            x = numeric(col)
            x = x[np.isfinite(x)]
            info["kind"] = "numeric"
            info["unique"] = len(np.unique(x))
            if len(x):
                q = np.percentile(x, [0, 25, 50, 75, 100])
                std = x.std()
                info.update(mean=_f(x.mean()), std=_f(std), min=_f(q[0]), q1=_f(q[1]), median=_f(q[2]),
                            q3=_f(q[3]), max=_f(q[4]),
                            skew=_f(((x - x.mean()) ** 3).mean() / std ** 3) if std > 0 else 0.0,
                            zeros=int((x == 0).sum()))
        else:
            info["kind"] = "categorical"
            vc = pc.value_counts(col.drop_null() if hasattr(col, "drop_null") else pc.drop_null(col))
            vals, counts = vc.field("values").to_pylist(), vc.field("counts").to_pylist()
            order = np.argsort(counts)[::-1]
            info["unique"] = len(vals)
            info["top"] = [{"value": str(vals[i]), "count": int(counts[i])} for i in order[:10]]
        out.append(info)
    return out


def histogram(table: pa.Table, name: str, bins: int = 30) -> dict:
    col = column(table, name)
    if not is_numeric(col):
        return {"kind": "categorical", **value_counts(table, name)}
    x = numeric(col)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"kind": "numeric", "counts": [], "edges": []}
    counts, edges = np.histogram(x, bins=max(1, min(bins, 200)))
    return {"kind": "numeric", "counts": counts.tolist(), "edges": edges.tolist()}


def value_counts(table: pa.Table, name: str, limit: int = 30) -> dict:
    col = column(table, name)
    vc = pc.value_counts(col)
    vals, counts = vc.field("values").to_pylist(), vc.field("counts").to_pylist()
    order = np.argsort(counts)[::-1]
    shown = [{"value": "(missing)" if vals[i] is None else str(vals[i]), "count": int(counts[i])} for i in order[:limit]]
    total = int(sum(counts))
    return {"values": shown, "total": total, "distinct": len(vals),
            "other": total - sum(v["count"] for v in shown)}


def _rank(x: np.ndarray) -> np.ndarray:
    order = x.argsort()
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x))
    return ranks


def correlation(table: pa.Table, method: str = "pearson", max_cols: int = 30) -> dict:
    names = [c for c in table.column_names if is_numeric(table.column(c))][:max_cols]
    if len(names) < 2:
        return {"columns": names, "matrix": []}
    m = np.column_stack([numeric(table.column(c)) for c in names])
    m = m[np.isfinite(m).all(axis=1)]
    if len(m) < 3:
        return {"columns": names, "matrix": [], "rows_used": len(m)}
    if method == "spearman":
        m = np.column_stack([_rank(m[:, i]) for i in range(m.shape[1])])
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(m, rowvar=False)
    return {"columns": names, "matrix": [[_f(v) for v in row] for row in c], "rows_used": len(m), "method": method}


def scatter(table: pa.Table, x: str, y: str, color: str | None = None, seed: int = 0) -> dict:
    xs, ys = numeric(column(table, x)), numeric(column(table, y))
    mask = np.isfinite(xs) & np.isfinite(ys)
    idx = np.flatnonzero(mask)
    if len(idx) > MAX_POINTS:
        idx = np.sort(np.random.default_rng(seed).choice(idx, MAX_POINTS, replace=False))
    out = {"x": xs[idx].tolist(), "y": ys[idx].tolist(), "points": len(idx), "available": int(mask.sum())}
    if color:
        c = column(table, color).take(pa.array(idx)).to_pylist()
        out["color"] = [None if v is None else str(v) for v in c]
    return out


def _box(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = x[(x >= lo) & (x <= hi)]
    out = x[(x < lo) | (x > hi)]
    return {"n": len(x), "q1": float(q1), "median": float(med), "q3": float(q3),
            "whisker_low": float(inside.min()) if len(inside) else float(q1),
            "whisker_high": float(inside.max()) if len(inside) else float(q3),
            "outliers": len(out), "outlier_sample": out[:50].tolist()}


def boxplot(table: pa.Table, name: str, by: str | None = None) -> dict:
    x = numeric(column(table, name))
    if not by:
        return {"groups": [{"group": name, **_box(x)}]}
    g = column(table, by).to_pylist()
    groups: dict[str, list[int]] = {}
    for i, v in enumerate(g):
        groups.setdefault("(missing)" if v is None else str(v), []).append(i)
    top = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:20]
    return {"groups": [{"group": k, **_box(x[np.array(v)])} for k, v in top]}


def outliers(table: pa.Table) -> list[dict]:
    out = []
    for name in table.column_names:
        col = table.column(name)
        if is_numeric(col) and not pa.types.is_boolean(col.type):
            b = _box(numeric(col))
            if b["n"]:
                out.append({"column": name, "outliers": b["outliers"], "pct": b["outliers"] / b["n"],
                            "low": b["whisker_low"], "high": b["whisker_high"]})
    return sorted(out, key=lambda r: -r["outliers"])


# ------------------------------------------------------------------ seaborn-style plots
# Groups that get a colour are capped at the 5-slot chart palette (top 4 + Other);
# groups laid out along an axis (violin, strip, bar categories) are capped at 15.
HUE_LIMIT = 5
AXIS_LIMIT = 15
KDE_POINTS = 5_000


def _labels(table: pa.Table, name: str) -> list[str]:
    return ["(missing)" if v is None else str(v) for v in column(table, name).to_pylist()]


def _groups(table: pa.Table, by: str | None, limit: int, fold: bool, rows: np.ndarray | None = None) -> list[tuple[str, np.ndarray]]:
    """[(label, row indices)] largest first. With fold, groups past the limit merge into 'Other'."""
    rows = np.arange(table.num_rows) if rows is None else rows
    if not by:
        return [("all", rows)]
    labels = np.array(_labels(table, by), dtype=object)[rows]
    names, inv, counts = np.unique(labels.astype(str), return_inverse=True, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    keep = order[: limit - 1] if fold and len(names) > limit else order[:limit]
    out = [(str(names[k]), rows[inv == k]) for k in keep]
    if fold and len(names) > limit:
        rest = np.isin(inv, order[limit - 1:])
        out.append(("Other", rows[rest]))
    return out


def _finite(x: np.ndarray) -> np.ndarray:
    return x[np.isfinite(x)]


def _bandwidth(x: np.ndarray) -> float:
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    q1, q3 = np.percentile(x, [25, 75]) if len(x) else (0, 0)
    spread = min(sd, (q3 - q1) / 1.349) if q3 > q1 else sd
    return float(0.9 * spread * len(x) ** -0.2) if spread > 0 else 1.0


def _density(x: np.ndarray, grid: np.ndarray, seed: int = 0) -> list[float]:
    """Gaussian KDE (Silverman bandwidth), evaluated on a shared grid."""
    if len(x) < 2:
        return [0.0] * len(grid)
    if len(x) > KDE_POINTS:
        x = np.random.default_rng(seed).choice(x, KDE_POINTS, replace=False)
    h = _bandwidth(x)
    z = (grid[:, None] - x[None, :]) / h
    return (np.exp(-0.5 * z * z).sum(axis=1) / (len(x) * h * np.sqrt(2 * np.pi))).tolist()


def _grid(values: list[np.ndarray], n: int = 120) -> np.ndarray:
    allv = np.concatenate([v for v in values if len(v)]) if any(len(v) for v in values) else np.array([0.0, 1.0])
    lo, hi = float(allv.min()), float(allv.max())
    pad = _bandwidth(allv) * 2 if len(allv) > 1 else 1.0
    return np.linspace(lo - pad, hi + pad, n)


def kde(table: pa.Table, name: str, by: str | None = None) -> dict:
    x = numeric(column(table, name))
    groups = [(g, _finite(x[idx])) for g, idx in _groups(table, by, HUE_LIMIT, fold=True)]
    grid = _grid([v for _, v in groups])
    return {"grid": grid.tolist(), "series": [{"group": g, "n": len(v), "density": _density(v, grid)} for g, v in groups]}


def violin(table: pa.Table, name: str, by: str | None = None) -> dict:
    x = numeric(column(table, name))
    groups = [(g, _finite(x[idx])) for g, idx in _groups(table, by, AXIS_LIMIT, fold=False)]
    lo = min((v.min() for _, v in groups if len(v)), default=0.0)
    hi = max((v.max() for _, v in groups if len(v)), default=1.0)
    grid = np.linspace(lo, hi, 80)  # violins are cut at the data range, as seaborn's cut=0
    return {"grid": grid.tolist(), "groups": [{"group": g, "density": _density(v, grid), **_box(v)} for g, v in groups]}


def ecdf(table: pa.Table, name: str, by: str | None = None, points: int = 300) -> dict:
    x = numeric(column(table, name))
    out = []
    for g, idx in _groups(table, by, HUE_LIMIT, fold=True):
        v = np.sort(_finite(x[idx]))
        if not len(v):
            continue
        pick = np.unique(np.linspace(0, len(v) - 1, min(points, len(v))).astype(int))
        out.append({"group": g, "n": len(v), "x": v[pick].tolist(), "y": ((pick + 1) / len(v)).tolist()})
    return {"series": out}


def strip(table: pa.Table, name: str, by: str | None = None, per_group: int = 150, seed: int = 0) -> dict:
    x = numeric(column(table, name))
    rng = np.random.default_rng(seed)
    out = []
    for g, idx in _groups(table, by, AXIS_LIMIT, fold=False):
        v = _finite(x[idx])
        shown = rng.choice(v, per_group, replace=False) if len(v) > per_group else v
        out.append({"group": g, "n": len(v), "values": shown.tolist()})
    return {"groups": out}


def _mean_ci(v: np.ndarray) -> tuple[float | None, float | None, float | None]:
    if not len(v):
        return None, None, None
    m = float(v.mean())
    half = 1.96 * float(v.std(ddof=1)) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return m, m - half, m + half


def bar(table: pa.Table, x: str, y: str | None = None, hue: str | None = None) -> dict:
    """Count plot without y; mean of y with a 95% confidence interval with y (seaborn barplot)."""
    cats = _groups(table, x, AXIS_LIMIT, fold=False)
    hues = [g for g, _ in _groups(table, hue, HUE_LIMIT, fold=True)] if hue else ["all"]
    hue_of = None
    if hue:
        hue_of = np.empty(table.num_rows, dtype=object)
        for g, idx in _groups(table, hue, HUE_LIMIT, fold=True):
            hue_of[idx] = g
    yv = numeric(column(table, y)) if y else None
    series = []
    for h in hues:
        vals, lows, highs = [], [], []
        for _, idx in cats:
            sel = idx if hue_of is None else idx[hue_of[idx] == h]
            if yv is None:
                vals.append(len(sel))
                lows.append(None)
                highs.append(None)
            else:
                m, lo, hi = _mean_ci(_finite(yv[sel]))
                vals.append(m)
                lows.append(lo)
                highs.append(hi)
        series.append({"group": h, "values": vals, "ci_low": lows, "ci_high": highs})
    return {"categories": [g for g, _ in cats], "series": series, "stat": "mean" if y else "count"}


def line(table: pa.Table, x: str, y: str, hue: str | None = None, bins: int = 60) -> dict:
    """Mean of y over x with a 95% band (seaborn lineplot). Many distinct x values are binned."""
    xv, yv = numeric(column(table, x)), numeric(column(table, y))
    ok = np.isfinite(xv) & np.isfinite(yv)
    uniq = np.unique(xv[ok])
    binned = len(uniq) > bins
    edges = np.linspace(uniq.min(), uniq.max(), bins + 1) if binned and len(uniq) else None
    out = []
    for g, idx in _groups(table, hue, HUE_LIMIT, fold=True):
        idx = idx[ok[idx]]
        keys = np.clip(np.digitize(xv[idx], edges[1:-1]), 0, bins - 1) if binned else xv[idx]
        pts = []
        for k in np.unique(keys):
            sel = idx[keys == k]
            m, lo, hi = _mean_ci(yv[sel])
            at = float((edges[int(k)] + edges[int(k) + 1]) / 2) if binned else float(k)
            pts.append({"x": at, "y": m, "low": lo, "high": hi, "n": len(sel)})
        out.append({"group": g, "points": pts})
    return {"series": out, "binned": binned}


def regression(table: pa.Table, x: str, y: str, seed: int = 0) -> dict:
    """Least-squares line with a 95% confidence band for the mean (seaborn regplot), plus a point sample."""
    xv, yv = numeric(column(table, x)), numeric(column(table, y))
    ok = np.isfinite(xv) & np.isfinite(yv)
    xs, ys = xv[ok], yv[ok]
    n = len(xs)
    pts = scatter(table, x, y, None, seed)
    if n < 3 or np.ptp(xs) == 0:
        return {**pts, "fit": None}
    slope, intercept = np.polyfit(xs, ys, 1)
    resid = ys - (slope * xs + intercept)
    s = np.sqrt((resid ** 2).sum() / (n - 2))
    sxx = ((xs - xs.mean()) ** 2).sum()
    gx = np.linspace(xs.min(), xs.max(), 50)
    gy = slope * gx + intercept
    half = 1.96 * s * np.sqrt(1 / n + (gx - xs.mean()) ** 2 / sxx)
    r = float(np.corrcoef(xs, ys)[0, 1])
    return {**pts, "fit": {"slope": float(slope), "intercept": float(intercept), "r": r, "r2": r * r, "n": n,
                           "x": gx.tolist(), "y": gy.tolist(), "low": (gy - half).tolist(), "high": (gy + half).tolist()}}


def joint(table: pa.Table, x: str, y: str, hue: str | None = None, seed: int = 0) -> dict:
    """Scatter with each axis' marginal distribution (seaborn jointplot)."""
    return {**scatter(table, x, y, hue, seed), "x_hist": histogram(table, x, 30), "y_hist": histogram(table, y, 30)}


def pair(table: pa.Table, columns: list[str], hue: str | None = None, rows: int = 600, seed: int = 0) -> dict:
    """A shared sample of complete rows for a pair grid (seaborn pairplot), plus per-column histograms."""
    cols = [c for c in columns if is_numeric(column(table, c))][:5]
    if len(cols) < 2:
        raise ValueError("Pick at least two numeric columns")
    m = np.column_stack([numeric(table.column(c)) for c in cols])
    idx = np.flatnonzero(np.isfinite(m).all(axis=1))
    if len(idx) > rows:
        idx = np.sort(np.random.default_rng(seed).choice(idx, rows, replace=False))
    out = {"columns": cols, "values": {c: m[idx, i].tolist() for i, c in enumerate(cols)}, "rows": len(idx),
           "histograms": {c: histogram(table, c, 20) for c in cols}}
    if hue:
        labels = np.empty(table.num_rows, dtype=object)
        for g, gi in _groups(table, hue, HUE_LIMIT, fold=True):
            labels[gi] = g
        out["hue"] = labels[idx].tolist()
    return out


def qq(table: pa.Table, name: str, points: int = 200) -> dict:
    """Normal Q-Q: standardized sample quantiles against standard normal quantiles.

    Points on the y = x line mean the column is close to normal; a bow means skew,
    an S means heavy or light tails.
    """
    x = np.sort(_finite(numeric(column(table, name))))
    if len(x) < 3:
        raise ValueError(f"'{name}' needs at least 3 numeric values for a Q-Q plot")
    sd = x.std(ddof=1)
    z = (x - x.mean()) / sd if sd > 0 else x - x.mean()
    pick = np.unique(np.linspace(0, len(x) - 1, min(points, len(x))).astype(int))
    nd = NormalDist()
    theory = [nd.inv_cdf((i + 0.5) / len(x)) for i in pick]
    return {"n": len(x), "theoretical": theory, "sample": z[pick].tolist(),
            "skew": _f(((z ** 3).mean()) if sd > 0 else 0.0)}


def _top(values: list[str], limit: int = AXIS_LIMIT) -> list[str]:
    return [k for k, _ in Counter(values).most_common(limit)]


def crosstab(table: pa.Table, x: str, y: str, normalize: str = "none") -> dict:
    """Counts for every pair of categories (top 15 of each), optionally as row or overall shares."""
    xs, ys = _labels(table, x), _labels(table, y)
    rows, cols = _top(xs), _top(ys)
    ri, ci = {k: i for i, k in enumerate(rows)}, {k: i for i, k in enumerate(cols)}
    m = np.zeros((len(rows), len(cols)))
    for a, b in zip(xs, ys, strict=True):
        if a in ri and b in ci:
            m[ri[a], ci[b]] += 1
    if normalize == "row":
        m = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    elif normalize == "all":
        m = m / max(m.sum(), 1)
    return {"rows": rows, "cols": cols, "matrix": m.tolist(), "normalize": normalize,
            "other_rows": len(set(xs)) - len(rows), "other_cols": len(set(ys)) - len(cols)}


def missing_map(table: pa.Table, bands: int = 20) -> dict:
    """Share of missing values per column, in equal bands of rows (in file order).

    Columns with nothing missing are left out, so the map shows only what needs attention.
    """
    n = table.num_rows
    cols, matrix, totals = [], [], []
    edges = np.linspace(0, n, min(bands, max(n, 1)) + 1).astype(int)
    for name in table.column_names:
        col = table.column(name)
        miss = np.asarray(col.is_null().to_numpy(zero_copy_only=False), dtype=bool)
        if is_numeric(col) and not pa.types.is_boolean(col.type):
            miss |= ~np.isfinite(numeric(col))
        if not miss.any():
            continue
        cols.append(name)
        totals.append(float(miss.mean()))
        matrix.append([float(miss[a:b].mean()) if b > a else 0.0 for a, b in itertools.pairwise(edges)])
    order = np.argsort(-np.array(totals), kind="stable") if totals else []
    return {"columns": [cols[i] for i in order], "missing": [totals[i] for i in order],
            "matrix": [matrix[i] for i in order], "bands": [[int(a), int(b)] for a, b in itertools.pairwise(edges)],
            "complete_columns": table.num_columns - len(cols)}


def cluster_correlation(table: pa.Table, method: str = "pearson") -> dict:
    """Correlation matrix reordered by average-linkage clustering on 1 − |r| (seaborn clustermap)."""
    base = correlation(table, method)
    names, mat = base["columns"], base.get("matrix") or []
    if len(mat) < 2:
        return {**base, "merges": [], "order": list(range(len(names)))}
    r = np.nan_to_num(np.array(mat, dtype=float))
    dist = 1 - np.abs(r)
    clusters = {i: [i] for i in range(len(names))}
    merges, next_id = [], len(names)
    while len(clusters) > 1:
        keys = list(clusters)
        best = None
        for a_i, a in enumerate(keys):
            for b in keys[a_i + 1:]:
                d = dist[np.ix_(clusters[a], clusters[b])].mean()
                if best is None or d < best[0]:
                    best = (d, a, b)
        d, a, b = best
        merges.append([a, b, float(d), len(clusters[a]) + len(clusters[b])])
        clusters[next_id] = clusters.pop(a) + clusters.pop(b)
        next_id += 1
    order = next(iter(clusters.values()))
    return {**base, "columns": [names[i] for i in order], "matrix": [[_f(r[i, j]) for j in order] for i in order],
            "order": order, "original": names, "merges": merges}


# ------------------------------------------------------------------ time series

def _temporal(col: pa.ChunkedArray) -> bool:
    return pa.types.is_timestamp(col.type) or pa.types.is_date(col.type) or pa.types.is_time(col.type)


FREQS = {"hour": 3600, "day": 86400, "week": 7 * 86400, "month": None}
SEASON = {"hour": 24, "day": 7, "week": 52, "month": 12}


def timestamps(col: pa.ChunkedArray) -> np.ndarray:
    """Seconds since 1970 as floats (NaN where a value isn't a date)."""
    t = col.type
    if pa.types.is_timestamp(t) or pa.types.is_date(t):
        arr = pc.cast(col, pa.timestamp("s"), safe=False)  # dropping sub-second detail is fine here
        return pc.cast(arr, pa.int64()).to_numpy(zero_copy_only=False).astype(float)
    if is_numeric(col):
        raise ValueError("Pick a date or time column for the time axis")
    s = pc.cast(col, pa.string())
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d", "%Y-%m"):
        parsed = pc.strptime(s, format=fmt, unit="s", error_is_null=True)
        if parsed.null_count <= col.null_count + 0.3 * len(col):  # a few odd values become gaps
            return pc.cast(parsed, pa.int64()).to_numpy(zero_copy_only=False).astype(float)
    raise ValueError("The time column has values that don't read as dates (expected e.g. 2026-01-31 or 2026-01-31 14:00:00)")


def _period_keys(ts: np.ndarray, freq: str) -> np.ndarray:
    if freq == "month":
        d = ts.astype("datetime64[s]").astype("datetime64[M]")
        return d.astype(np.int64).astype(float)
    return np.floor(ts / FREQS[freq])


def _key_to_iso(k: float, freq: str) -> str:
    if freq == "month":
        return str(np.datetime64(int(k), "M"))
    return str(np.datetime64(int(k * FREQS[freq]), "s"))


def acf(y: np.ndarray, max_lag: int) -> list[float]:
    y = y - y.mean()
    denom = (y * y).sum()
    if denom == 0:
        return [1.0] + [0.0] * max_lag
    return [1.0] + [float((y[:-k] * y[k:]).sum() / denom) for k in range(1, max_lag + 1)]


def timeseries(table: pa.Table, time: str, value: str | None = None, freq: str = "auto") -> dict:
    """Aggregate per period, then trend (moving average over one season), seasonal pattern,
    remainder and autocorrelation, all on the per-period series. Without a value column it counts rows."""
    ts = timestamps(column(table, time))
    y = numeric(column(table, value)) if value else np.ones(len(ts))
    ok = np.isfinite(ts) & np.isfinite(y)
    ts, y = ts[ok], y[ok]
    if len(ts) < 3:
        raise ValueError("Not enough rows with a date and a value")
    if freq == "auto":
        span = ts.max() - ts.min()
        freq = "hour" if span <= 14 * 86400 else "day" if span <= 2 * 365 * 86400 else "week" if span <= 10 * 365 * 86400 else "month"
    if freq not in FREQS:
        raise ValueError("Period must be hour, day, week, month or auto")
    keys = _period_keys(ts, freq)
    uniq, inv = np.unique(keys, return_inverse=True)
    # Fill the gaps so lags and seasons line up with calendar time.
    full = np.arange(uniq.min(), uniq.max() + 1)
    if len(full) > 5000:
        raise ValueError(f"That's {len(full):,} {freq}s; choose a longer period")
    sums = np.bincount(inv, weights=y, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq))
    series = np.full(len(full), np.nan)
    cnt = np.zeros(len(full), dtype=int)
    pos = (uniq - full[0]).astype(int)
    series[pos] = sums / counts if value else counts
    cnt[pos] = counts
    filled = series.copy()
    nans = np.isnan(filled)
    if nans.any():
        filled[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(~nans), filled[~nans])
    m = SEASON[freq]
    trend = np.full(len(filled), np.nan)
    if len(filled) >= m:
        kernel = np.ones(m) / m
        if m % 2 == 0:  # centred 2xm moving average, as in classical decomposition
            kernel = np.convolve(kernel, [0.5, 0.5])
        half = len(kernel) // 2
        trend[half:len(filled) - half] = np.convolve(filled, kernel, mode="valid")
    seasonal = np.full(len(filled), np.nan)
    if len(filled) >= 2 * m:
        detr = filled - trend
        idx = np.arange(len(filled)) % m
        means = np.array([np.nanmean(detr[idx == i]) for i in range(m)])
        means -= means.mean()
        seasonal = means[idx]
    resid = filled - trend - np.nan_to_num(seasonal)
    max_lag = int(min(40, len(filled) // 2))
    points = [{"t": _key_to_iso(k, freq), "y": _f(series[i]) if not np.isnan(series[i]) else None, "n": int(cnt[i]),
               "trend": _f(trend[i]) if np.isfinite(trend[i]) else None,
               "seasonal": _f(seasonal[i]) if np.isfinite(seasonal[i]) else None,
               "resid": _f(resid[i]) if np.isfinite(resid[i]) else None} for i, k in enumerate(full)]
    # Calendar profiles from the raw rows.
    dt = ts.astype("datetime64[s]")
    dow = ((dt.astype("datetime64[D]").astype(np.int64) + 3) % 7).astype(int)  # 1970-01-01 was a Thursday
    month = (dt.astype("datetime64[M]").astype(np.int64) % 12).astype(int)
    hour = ((ts % 86400) // 3600).astype(int)

    def profile(k: np.ndarray, labels: list[str]) -> list[dict]:
        out = []
        for i, lab in enumerate(labels):
            sel = y[k == i]
            out.append({"label": lab, "mean": _f(sel.mean()) if value and len(sel) else (float(len(sel)) if not value else None), "n": len(sel)})
        return out

    return {
        "freq": freq, "season_length": m, "value": value, "periods": len(full), "missing_periods": int(nans.sum()),
        "points": points,
        "acf": acf(filled, max_lag) if max_lag >= 1 else [1.0],
        "acf_band": _f(1.96 / np.sqrt(len(filled))),
        "by_weekday": profile(dow, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]),
        "by_month": profile(month, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]),
        "by_hour": profile(hour, [f"{h:02d}" for h in range(24)]) if np.any(ts % 86400) else [],
    }


# ------------------------------------------------------------------ text

STOPWORDS = frozenset(["a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have", "he", "her", "his", "i", "if", "in", "into", "is", "it", "its", "me", "my", "no", "not", "of", "on", "or", "our", "she", "so", "that", "the", "their", "them", "then", "there", "these", "they", "this", "to", "too", "us", "was", "we", "were", "what", "when", "which", "who", "will", "with", "you", "your"])


def text_stats(table: pa.Table, name: str, top: int = 25) -> dict:
    import re
    from collections import Counter

    col = column(table, name)
    if is_numeric(col) or _temporal(col):
        raise ValueError("Pick a text column")
    values = [v for v in pc.cast(col, pa.string()).to_pylist()]
    texts = [v for v in values if v is not None]
    word_re = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)
    chars, words, words_c, bigrams = [], [], Counter(), Counter()
    empty = 0
    for t in texts:
        toks = [w.lower() for w in word_re.findall(t)]
        chars.append(len(t))
        words.append(len(toks))
        if not t.strip():
            empty += 1
        kept = [w for w in toks if w not in STOPWORDS and len(w) > 1]
        words_c.update(kept)
        bigrams.update(f"{a} {b}" for a, b in itertools.pairwise(kept))
    if not texts:
        raise ValueError("The column has no text")
    ch, wd = np.array(chars, float), np.array(words, float)

    def hist(x):
        c, e = np.histogram(x, bins=30)
        return {"counts": c.tolist(), "edges": e.tolist()}

    return {"rows": len(values), "missing": len(values) - len(texts), "empty": empty,
            "distinct": len(set(texts)), "vocabulary": len(words_c),
            "chars": {"mean": _f(ch.mean()), "median": _f(np.median(ch)), "max": int(ch.max()), **hist(ch)},
            "words": {"mean": _f(wd.mean()), "median": _f(np.median(wd)), "max": int(wd.max()), **hist(wd)},
            "top_words": [{"value": w, "count": c} for w, c in words_c.most_common(top)],
            "top_bigrams": [{"value": w, "count": c} for w, c in bigrams.most_common(top)]}


# ------------------------------------------------------------------ data quality

def quality(table: pa.Table, target: str | None = None) -> dict:
    """Plain warnings about columns that usually hurt a model, each with the reason and a suggested step."""
    n = table.num_rows
    warnings: list[dict] = []

    def warn(col, kind, severity, message, fix=None):
        warnings.append({"column": col, "kind": kind, "severity": severity, "message": message, "fix": fix})

    if n == 0:
        return {"warnings": [], "duplicate_rows": 0}
    nums: dict[str, np.ndarray] = {}
    for name in table.column_names:
        col = table.column(name)
        miss = col.null_count / n
        if miss >= 0.4:
            warn(name, "missing", "high" if miss > 0.7 else "medium", f"{miss:.0%} of values are missing",
                 "Drop the column, or fill it and add a missing flag")
        vc = pc.value_counts(col.drop_null() if hasattr(col, "drop_null") else pc.drop_null(col))
        counts = np.array(vc.field("counts").to_pylist() or [0])
        distinct = len(vc)
        present = n - col.null_count
        if distinct <= 1:
            warn(name, "constant", "high", "Every row has the same value, so it can't help a model", "Drop the column")
            continue
        if present and counts.max() / present >= 0.99:
            warn(name, "near_constant", "low", f"{counts.max() / present:.1%} of rows share one value", "Consider dropping it")
        if is_numeric(col):
            x = numeric(col)
            nums[name] = x
            if pa.types.is_integer(col.type) and distinct == present and present > 50:
                d = np.diff(x[np.isfinite(x)])
                if len(d) and (np.all(d > 0) or np.all(d < 0)):
                    warn(name, "id_like", "medium", "Every value is unique and they only go up: looks like a row id",
                         "Drop it from the features")
        elif _temporal(col):
            pass  # dates are expected to be unique; the date-parts step turns them into features
        else:
            if present > 50 and distinct / present > 0.95:
                warn(name, "id_like", "medium", "Almost every value is unique: looks like an id or free text",
                     "Drop it, or use the text-to-TF-IDF step if it's text")
            elif distinct > 100:
                warn(name, "high_cardinality", "low", f"{distinct:,} distinct categories; one-hot would make many columns",
                     "Use target or frequency encoding, or cap the categories")
    dup = _duplicate_rows(table)
    if dup:
        warnings.append({"column": None, "kind": "duplicates", "severity": "medium" if dup / n > 0.01 else "low",
                         "message": f"{dup:,} rows are exact duplicates of another row", "fix": "Add the Remove duplicates step"})
    names = list(nums)
    if 2 <= len(names) <= 60:
        M = np.vstack([nums[c] for c in names])
        ok = np.all(np.isfinite(M), axis=0)
        if ok.sum() > 10:
            with np.errstate(invalid="ignore", divide="ignore"):
                C = np.corrcoef(M[:, ok])
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    if target in (names[i], names[j]):
                        continue
                    if np.isfinite(C[i, j]) and abs(C[i, j]) >= 0.95:
                        warn(f"{names[i]}, {names[j]}", "correlated", "low",
                             f"These two move together (r = {C[i, j]:.2f}); one of them adds little", "Drop one of them")
    if target:
        warnings += _leakage(table, target, nums)
    order = {"high": 0, "medium": 1, "low": 2}
    warnings.sort(key=lambda w: order[w["severity"]])
    return {"warnings": warnings, "duplicate_rows": dup, "target": target}


def _duplicate_rows(table: pa.Table) -> int:
    if table.num_columns == 0:
        return 0
    try:
        grouped = table.group_by(table.column_names, use_threads=False).aggregate([])
        return table.num_rows - grouped.num_rows
    except (pa.ArrowNotImplementedError, pa.ArrowInvalid, pa.ArrowTypeError):
        return 0


def _leakage(table: pa.Table, target: str, nums: dict) -> list[dict]:
    """Features that predict the target almost perfectly are usually computed from it, or recorded after it."""
    out = []
    y = column(table, target)
    y_num = numeric(y) if is_numeric(y) else None
    y_lab = np.array(pc.cast(y, pa.string()).to_pylist(), dtype=object)
    for name in table.column_names:
        if name == target:
            continue
        col = table.column(name)
        if y_num is not None and name in nums:
            x = nums[name]
            ok = np.isfinite(x) & np.isfinite(y_num)
            if ok.sum() > 10 and x[ok].std() > 0 and y_num[ok].std() > 0:
                r = float(np.corrcoef(x[ok], y_num[ok])[0, 1])
                if abs(r) >= 0.98:
                    out.append({"column": name, "kind": "leakage", "severity": "high",
                                "message": f"Almost equal to the target (r = {r:.3f}); it may be computed from it",
                                "fix": "Check how it's made; drop it if it isn't known before the target"})
                    continue
        # A column whose every value maps to a single target value, with many distinct values, gives the answer away.
        labels = np.array(pc.cast(col, pa.string()).to_pylist(), dtype=object)
        ok = np.array([a is not None and b is not None for a, b in zip(labels, y_lab, strict=False)])
        if ok.sum() < 20:
            continue
        pairs = {}
        pure = True
        for a, b in zip(labels[ok], y_lab[ok], strict=False):
            if pairs.setdefault(a, b) != b:
                pure = False
                break
        if pure and 2 <= len(pairs) < ok.sum() * 0.5 and len(set(pairs.values())) > 1:
            out.append({"column": name, "kind": "leakage", "severity": "high",
                        "message": "Each value of this column always comes with the same target value",
                        "fix": "Check it isn't recorded after the outcome; drop it if so"})
    return out


# ------------------------------------------------------------------ drift between versions

def _psi(a: np.ndarray, b: np.ndarray) -> float:
    a = np.clip(a / max(a.sum(), 1), 1e-4, None)
    b = np.clip(b / max(b.sum(), 1), 1e-4, None)
    return float(((b - a) * np.log(b / a)).sum())


def drift(base: pa.Table, other: pa.Table) -> dict:
    """Population stability index per shared column: under 0.1 stable, 0.1 to 0.25 moderate, above 0.25 a real shift."""
    rows = []
    for name in base.column_names:
        if name not in other.column_names:
            rows.append({"column": name, "psi": None, "status": "removed"})
            continue
        a, b = base.column(name), other.column(name)
        if is_numeric(a) and is_numeric(b):
            x, y = _finite(numeric(a)), _finite(numeric(b))
            if not len(x) or not len(y):
                continue
            edges = np.unique(np.percentile(x, np.linspace(0, 100, 11)))
            if len(edges) < 2:
                edges = np.array([x.min() - 0.5, x.min() + 0.5])
            edges[0], edges[-1] = -np.inf, np.inf
            psi = _psi(np.histogram(x, edges)[0].astype(float), np.histogram(y, edges)[0].astype(float))
            detail = {"mean_before": _f(x.mean()), "mean_after": _f(y.mean())}
        else:
            va = _counts(a)
            vb = _counts(b)
            keys = sorted(set(va) | set(vb), key=lambda k: -va.get(k, 0))[:50]
            psi = _psi(np.array([va.get(k, 0) for k in keys], float), np.array([vb.get(k, 0) for k in keys], float))
            new = [k for k in vb if k not in va][:5]
            detail = {"new_values": new}
        status = "stable" if psi < 0.1 else "moderate" if psi < 0.25 else "shifted"
        rows.append({"column": name, "psi": round(psi, 4), "status": status,
                     "missing_before": a.null_count / max(len(a), 1), "missing_after": b.null_count / max(len(b), 1), **detail})
    for name in other.column_names:
        if name not in base.column_names:
            rows.append({"column": name, "psi": None, "status": "added"})
    rows.sort(key=lambda r: -(r["psi"] or 0))
    return {"columns": rows, "rows_before": base.num_rows, "rows_after": other.num_rows}


def _counts(col: pa.ChunkedArray) -> dict:
    vc = pc.value_counts(pc.cast(col, pa.string()))
    return {("(missing)" if v is None else v): int(c) for v, c in zip(vc.field("values").to_pylist(), vc.field("counts").to_pylist(), strict=False)}
