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
