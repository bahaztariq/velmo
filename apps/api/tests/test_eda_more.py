"""Time series, text, data quality, drift between versions, and image datasets."""

import io
import zipfile

import numpy as np
import pyarrow as pa
import pytest

from kerniq_api import eda


def _ts_csv(days=120):
    rows = ["day,sales,weekday_effect"]
    for i in range(days):
        d = np.datetime64("2026-01-05") + np.timedelta64(i, "D")  # a Monday
        weekly = [10, 12, 11, 13, 20, 30, 5][i % 7]
        rows.append(f"{d},{100 + i * 0.5 + weekly},{weekly}")
    return ("\n".join(rows) + "\n").encode()


def test_timeseries_finds_weekly_season_and_trend():
    t = pa.table({"day": pa.array(np.arange(np.datetime64("2026-01-05"), np.datetime64("2026-05-05")).astype("datetime64[s]")),
                  "sales": [100 + i * 0.5 + [10, 12, 11, 13, 20, 30, 5][i % 7] for i in range(120)]})
    out = eda.timeseries(t, "day", "sales")
    assert out["freq"] == "day" and out["season_length"] == 7 and out["periods"] == 120 and out["missing_periods"] == 0
    assert out["acf"][7] > out["acf"][3]  # weekly pattern shows at lag 7
    sat = next(p for p in out["by_weekday"] if p["label"] == "Sat")
    sun = next(p for p in out["by_weekday"] if p["label"] == "Sun")
    assert sat["mean"] > sun["mean"]
    trends = [p["trend"] for p in out["points"] if p["trend"] is not None]
    assert trends[-1] > trends[0]
    seas = [p["seasonal"] for p in out["points"][:7]]
    assert max(seas) == seas[5]  # Saturday


def test_timeseries_counts_rows_and_parses_strings():
    t = pa.table({"when": ["2026-01-01", "2026-01-01", "2026-01-03", "bad"]})
    out = eda.timeseries(t, "when", None, "day")
    assert [p["y"] for p in out["points"]] == [2.0, None, 1.0] and out["missing_periods"] == 1
    with pytest.raises(ValueError, match="date"):
        eda.timeseries(pa.table({"x": [1, 2, 3]}), "x", None)


def test_text_stats():
    t = pa.table({"review": ["Great product, great price!", "Bad. Very bad price", None, "   "]})
    out = eda.text_stats(t, "review")
    assert out["missing"] == 1 and out["empty"] == 1
    top = {w["value"]: w["count"] for w in out["top_words"]}
    assert top["great"] == 2 and top["bad"] == 2 and "very" in top and "the" not in top
    assert {"value": "great price", "count": 1} in out["top_bigrams"]


def test_quality_warnings_and_leakage():
    n = 200
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, n)
    t = pa.table({"id": np.arange(n), "const": ["x"] * n, "mostly_missing": [None] * 150 + list(range(50)),
                  "a": rng.normal(size=n), "status_after": np.where(y == 1, "refunded", "kept"),
                  "score": y * 10.0 + rng.normal(scale=0.01, size=n), "y": y})
    out = eda.quality(t, target="y")
    kinds = {(w["column"], w["kind"]) for w in out["warnings"]}
    assert ("const", "constant") in kinds and ("id", "id_like") in kinds and ("mostly_missing", "missing") in kinds
    assert ("score", "leakage") in kinds and ("status_after", "leakage") in kinds
    assert ("a", "leakage") not in kinds
    assert out["warnings"][0]["severity"] == "high"


def test_quality_duplicates():
    out = eda.quality(pa.table({"a": [1, 1, 2], "b": ["x", "x", "y"]}))
    assert out["duplicate_rows"] == 1


def test_drift():
    rng = np.random.default_rng(1)
    a = pa.table({"x": rng.normal(0, 1, 3000), "c": ["a"] * 1500 + ["b"] * 1500, "gone": [1] * 3000})
    b = pa.table({"x": rng.normal(1.5, 1, 3000), "c": ["a"] * 1480 + ["b"] * 1500 + ["new"] * 20, "added": [0] * 3000})
    out = {r["column"]: r for r in eda.drift(a, b)["columns"]}
    assert out["x"]["status"] == "shifted" and out["c"]["status"] == "stable" and out["c"]["new_values"] == ["new"]
    assert out["gone"]["status"] == "removed" and out["added"]["status"] == "added"


async def test_endpoints(client, project):
    r = await client.post(f"/api/projects/{project['id']}/datasets", files={"file": ("sales.csv", _ts_csv())})
    ds = r.json()
    base = f"/api/datasets/{ds['id']}/eda"
    r = await client.get(f"{base}/timeseries", params={"time": "day", "value": "sales"})
    assert r.status_code == 200, r.text and r.json()["freq"] == "day"
    assert (await client.get(f"{base}/quality", params={"target": "sales"})).status_code == 200
    assert (await client.get(f"{base}/text", params={"column": "sales"})).status_code == 422
    r = await client.get(f"{base}/qq", params={"column": "sales"})
    assert r.status_code == 200 and len(r.json()["theoretical"]) == len(r.json()["sample"])
    assert (await client.get(f"{base}/crosstab", params={"x": "day", "y": "sales", "normalize": "row"})).status_code == 200
    assert (await client.get(f"{base}/crosstab", params={"x": "day", "y": "sales", "normalize": "bad"})).status_code == 422
    assert (await client.get(f"{base}/missing")).status_code == 200
    r = await client.post(f"/api/datasets/{ds['id']}/versions", files={"file": ("sales.csv", _ts_csv(200))})
    assert r.status_code == 201, r.text
    r = await client.get(f"{base}/drift", params={"base": 1, "version": 2})
    assert r.status_code == 200 and r.json()["rows_before"] == 120 and r.json()["rows_after"] == 200


def _png(w, h):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (200, 30, 30)).save(buf, "PNG")
    return buf.getvalue()


async def test_image_overview_and_file(client, project):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i in range(5):
            z.writestr(f"cats/c{i}.png", _png(32, 24))
        for i in range(3):
            z.writestr(f"dogs/d{i}.png", _png(64, 64))
    r = await client.post(f"/api/projects/{project['id']}/datasets", files={"file": ("pets.zip", buf.getvalue())})
    assert r.status_code == 201, r.text
    ds = r.json()["id"]
    out = (await client.get(f"/api/datasets/{ds}/images/overview", params={"per_class": 2})).json()
    assert out["classes"] == {"cats": 5, "dogs": 3} and len(out["samples"]["cats"]) == 2
    assert out["width"]["min"] == 32 and out["width"]["max"] == 64 and not out["same_size"]
    name = out["samples"]["dogs"][0]
    r = await client.get(f"/api/datasets/{ds}/images/file", params={"name": name})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[:4] == b"\x89PNG"
    assert (await client.get(f"/api/datasets/{ds}/images/file", params={"name": "../../etc/passwd"})).status_code == 404


def test_timestamps_with_microseconds_and_timezone():
    ts = pa.array([1_700_000_000_123_456, 1_700_086_400_654_321, 1_700_172_800_000_001], pa.timestamp("us", tz="UTC"))
    t = pa.table({"at": ts, "v": [1.0, 2.0, 3.0]})
    out = eda.timeseries(t, "at", "v", "day")
    assert [p["y"] for p in out["points"]] == [1.0, 2.0, 3.0]
    assert not [w for w in eda.quality(pa.table({"at": pa.array(range(100), pa.timestamp("s"))}))["warnings"] if w["kind"] == "id_like"]
    with pytest.raises(ValueError, match="text"):
        eda.text_stats(t, "at")
