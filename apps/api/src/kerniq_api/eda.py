"""Exploratory data analysis on a bounded sample, with PyArrow and NumPy only.

Every result says whether it came from a sample and how many rows it used, so charts
never imply they cover the full dataset when they don't.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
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
