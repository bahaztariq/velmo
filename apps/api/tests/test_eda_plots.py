import numpy as np
import pyarrow as pa
import pytest

from kerniq_api import eda

rng = np.random.default_rng(1)
N = 400
x = rng.normal(0, 1, N)
T = pa.table({
    "x": x, "y": 3 * x + 1 + rng.normal(0, 0.5, N), "w": rng.normal(5, 2, N),
    "cat": [["a", "b", "c", "d", "e", "f", "g"][i % 7] for i in range(N)], "two": ["p" if i % 2 else "q" for i in range(N)],
})


def test_kde_integrates_to_one_and_folds_hue():
    out = eda.kde(T, "x", "cat")
    assert [s["group"] for s in out["series"]][-1] == "Other" and len(out["series"]) == eda.HUE_LIMIT
    g = np.array(out["grid"])
    assert np.trapezoid(out["series"][0]["density"], g) == pytest.approx(1.0, abs=0.05)


def test_violin_ecdf_strip():
    v = eda.violin(T, "w", "cat")
    assert len(v["groups"]) == 7 and all("median" in g for g in v["groups"])
    e = eda.ecdf(T, "x")
    assert e["series"][0]["y"][-1] == pytest.approx(1.0) and np.all(np.diff(e["series"][0]["x"]) >= 0)
    s = eda.strip(T, "x", "two", per_group=50)
    assert [len(g["values"]) for g in s["groups"]] == [50, 50]


def test_bar_count_and_mean_with_ci():
    c = eda.bar(T, "cat")
    assert c["stat"] == "count" and sum(c["series"][0]["values"]) == N
    m = eda.bar(T, "two", "w", "cat")
    assert m["stat"] == "mean" and len(m["series"]) == eda.HUE_LIMIT
    s = m["series"][0]
    assert all(lo <= v <= hi for v, lo, hi in zip(s["values"], s["ci_low"], s["ci_high"], strict=True) if v is not None)


def test_line_bins_many_x_values():
    out = eda.line(T, "x", "y", bins=20)
    assert out["binned"] and len(out["series"][0]["points"]) <= 20


def test_regression_recovers_slope():
    fit = eda.regression(T, "x", "y")["fit"]
    assert fit["slope"] == pytest.approx(3, abs=0.1) and fit["r2"] > 0.9
    assert all(lo <= y <= hi for lo, y, hi in zip(fit["low"], fit["y"], fit["high"], strict=True))


def test_joint_and_pair():
    j = eda.joint(T, "x", "y")
    assert sum(j["x_hist"]["counts"]) == N
    p = eda.pair(T, ["x", "y", "w", "cat"], "two")
    assert p["columns"] == ["x", "y", "w"] and len(p["hue"]) == p["rows"] == N
    with pytest.raises(ValueError):
        eda.pair(T, ["x", "cat"])


def test_cluster_correlation_groups_related_columns():
    out = eda.cluster_correlation(T)
    assert len(out["merges"]) == 2
    a, b, *_ = out["merges"][0]
    assert {out["original"][a], out["original"][b]} == {"x", "y"}  # the strongly related pair joins first
    assert out["matrix"][0][0] == pytest.approx(1.0)


def test_qq_is_near_the_diagonal_for_normal_data():
    out = eda.qq(T, "x")
    t, s = np.array(out["theoretical"]), np.array(out["sample"])
    assert np.all(np.diff(t) > 0) and np.all(np.diff(s) >= 0)
    assert np.corrcoef(t, s)[0, 1] > 0.99


def test_crosstab_counts_and_row_shares():
    c = eda.crosstab(T, "cat", "two")
    assert len(c["rows"]) == 7 and sorted(c["cols"]) == ["p", "q"]
    assert sum(map(sum, c["matrix"])) == N
    r = eda.crosstab(T, "cat", "two", "row")
    assert all(sum(row) == pytest.approx(1.0) for row in r["matrix"])


def test_missing_map_skips_complete_columns_and_sorts_by_share():
    t = pa.table({"a": [1.0, None, 3.0, None], "b": ["x", None, "y", "z"], "c": [1, 2, 3, 4]})
    m = eda.missing_map(t, bands=2)
    assert m["columns"] == ["a", "b"] and m["missing"] == [0.5, 0.25] and m["complete_columns"] == 1
    assert m["matrix"][0] == [0.5, 0.5] and m["bands"] == [[0, 2], [2, 4]]
