import asyncio
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kerniq_api import hub, imports
from kerniq_api.models import DatasetFormat, ImportSource


@pytest.mark.parametrize("source,raw,expected", [
    (ImportSource.huggingface, "stanfordnlp/imdb", "stanfordnlp/imdb"),
    (ImportSource.huggingface, "https://huggingface.co/datasets/stanfordnlp/imdb/viewer", "stanfordnlp/imdb"),
    (ImportSource.huggingface, "squad", "squad"),
    (ImportSource.kaggle, "https://www.kaggle.com/datasets/uciml/iris", "uciml/iris"),
    (ImportSource.kaggle, "uciml/iris", "uciml/iris"),
])
def test_normalize_ref(source, raw, expected):
    assert imports.normalize_ref(source, raw) == expected


@pytest.mark.parametrize("raw", ["iris", "a/b; rm -rf /", "../etc"])
def test_normalize_ref_rejects_bad_kaggle(raw):
    with pytest.raises(imports.ImportError_):
        imports.normalize_ref(ImportSource.kaggle, raw)


async def test_search_without_kaggle_key_uses_curated_list(client, user, monkeypatch):
    async def fake_hf(kind, q, limit, c):
        return [hub.HubItem("huggingface", "stanfordnlp/imdb", "stanfordnlp/imdb",
                            "https://huggingface.co/datasets/stanfordnlp/imdb", downloads=10)]
    monkeypatch.setattr(hub, "hf_search", fake_hf)
    res = (await client.get("/api/hub/datasets", params={"q": "iris"})).json()
    assert res["huggingface"] == "ok" and res["kaggle"] == "curated"
    sources = {(r["source"], r["id"]) for r in res["results"]}
    assert ("huggingface", "stanfordnlp/imdb") in sources
    assert ("kaggle", "uciml/iris") in sources
    assert "Kaggle API key" in res["kaggle_note"]


async def test_model_search_marks_gated(client, user, monkeypatch):
    async def fake_hf(kind, q, limit, c):
        return []
    monkeypatch.setattr(hub, "hf_search", fake_hf)
    res = (await client.get("/api/hub/models", params={"q": "llama", "source": "kaggle"})).json()
    assert res["results"][0]["id"] == "metaresearch/llama-3.2" and res["results"][0]["gated"]


async def _wait(client, job_id):
    for _ in range(100):
        job = (await client.get(f"/api/imports/{job_id}")).json()
        if job["status"] in ("completed", "failed"):
            return job
        await asyncio.sleep(0.05)
    raise AssertionError("import did not finish")


async def test_hf_import_creates_dataset(client, project, monkeypatch):
    async def fake_fetch(job_id, ref, options, work):
        out = work / "imdb-train.parquet"
        pq.write_table(pa.table({"text": ["good", "bad"], "label": [1, 0]}), out)
        return out, DatasetFormat.parquet, "imdb-train"
    monkeypatch.setattr(imports, "_fetch_hf", fake_fetch)
    r = await client.post(f"/api/projects/{project['id']}/imports",
                          json={"source": "huggingface", "ref": "https://huggingface.co/datasets/stanfordnlp/imdb"})
    assert r.status_code == 202 and r.json()["ref"] == "stanfordnlp/imdb"
    job = await _wait(client, r.json()["id"])
    assert job["status"] == "completed", job["message"]
    ds = (await client.get(f"/api/datasets/{job['dataset_id']}")).json()
    assert ds["name"] == "imdb-train" and ds["versions"][0]["row_count"] == 2
    assert ds["versions"][0]["profile"]["source"] == {"type": "huggingface", "ref": "stanfordnlp/imdb"}


async def test_failed_import_reports_reason(client, project, monkeypatch):
    async def fake_fetch(job_id, ref, options, work):
        raise PermissionError("This dataset is gated. Set KERNIQ_HF_TOKEN to access it.")
    monkeypatch.setattr(imports, "_fetch_hf", fake_fetch)
    r = await client.post(f"/api/projects/{project['id']}/imports",
                          json={"source": "huggingface", "ref": "meta-llama/private"})
    job = await _wait(client, r.json()["id"])
    assert job["status"] == "failed" and "gated" in job["message"]
    assert (await client.get(f"/api/projects/{project['id']}/datasets")).json() == []


def test_kaggle_file_picking(tmp_path):
    root = tmp_path / "kaggle"
    (root / "sub").mkdir(parents=True)
    (root / "small.csv").write_text("a\n1\n")
    (root / "sub" / "big.csv").write_text("a\n" + "1\n" * 100)
    (root / "notes.pdf").write_bytes(b"%PDF")
    p, fmt, _ = imports._pick_kaggle_file(root, None)
    assert p.name == "big.csv" and fmt == DatasetFormat.csv
    p, _, _ = imports._pick_kaggle_file(root, "small.csv")
    assert p.name == "small.csv"


def test_kaggle_image_folders_become_zip(tmp_path):
    root = tmp_path / "pets"
    for cls in ("cats", "dogs"):
        (root / cls).mkdir(parents=True)
        (root / cls / "1.jpg").write_bytes(b"jpg")
    p, fmt, _ = imports._pick_kaggle_file(root, None)
    assert fmt == DatasetFormat.images
    with zipfile.ZipFile(p) as zf:
        assert sorted(zf.namelist()) == ["cats/1.jpg", "dogs/1.jpg"]
