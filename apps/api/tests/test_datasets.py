import io
import json
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq

CSV = b"age,income,churned\n34,52000,0\n45,,1\n29,41000,0\n"


async def upload(client, project, name, data, **form):
    return await client.post(f"/api/projects/{project['id']}/datasets",
                             files={"file": (name, data)}, data=form)


async def test_csv_upload_profile_and_preview(client, project, tmp_path):
    r = await upload(client, project, "customers.csv", CSV)
    assert r.status_code == 201, r.text
    ds = r.json()
    assert ds["name"] == "customers" and ds["format"] == "csv"
    v = ds["versions"][0]
    assert v["row_count"] == 3 and v["size_bytes"] == len(CSV)
    cols = {c["name"]: c for c in v["profile"]["columns"]}
    assert cols["age"]["type"] == "integer"
    assert cols["income"]["missing"] == 1
    p = (await client.get(f"/api/datasets/{ds['id']}/preview?offset=1&limit=1")).json()
    assert p["columns"] == ["age", "income", "churned"]
    assert p["rows"] == [[45, None, 1]] and p["total"] == 3
    # stored under the data dir, not in the database
    assert list(tmp_path.rglob("customers.csv"))


async def test_jsonl_parquet_text(client, project):
    jsonl = b'{"text": "hi", "label": 1}\n{"text": "yo", "label": 0}\n'
    assert (await upload(client, project, "a.jsonl", jsonl)).json()["versions"][0]["row_count"] == 2

    buf = io.BytesIO()
    pq.write_table(pa.table({"x": list(range(25_000))}), buf)
    ds = (await upload(client, project, "big.parquet", buf.getvalue())).json()
    assert ds["versions"][0]["row_count"] == 25_000
    p = (await client.get(f"/api/datasets/{ds['id']}/preview?offset=20000&limit=3")).json()
    assert p["rows"] == [[20000], [20001], [20002]]

    txt = (await upload(client, project, "corpus.txt", b"hello world\n\nsecond line here\n")).json()
    prof = txt["versions"][0]["profile"]
    assert prof["lines"] == 2 and prof["whitespace_tokens"] == 5


async def test_json_array(client, project):
    data = json.dumps([{"a": 1}, {"a": 2}]).encode()
    assert (await upload(client, project, "r.json", data)).json()["versions"][0]["row_count"] == 2


async def test_image_zip_classes_and_image_endpoint(client, project):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("cats/1.png", b"\x89PNG fake")
        zf.writestr("cats/2.png", b"\x89PNG fake")
        zf.writestr("dogs/1.jpg", b"jpeg")
        zf.writestr("README.md", b"not an image")
    ds = (await upload(client, project, "pets.zip", buf.getvalue())).json()
    assert ds["format"] == "images"
    assert ds["versions"][0]["profile"]["classes"] == {"cats": 2, "dogs": 1}
    img = await client.get(f"/api/datasets/{ds['id']}/image", params={"member": "cats/1.png"})
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    bad = await client.get(f"/api/datasets/{ds['id']}/image", params={"member": "../../etc/passwd.png"})
    assert bad.status_code == 404


async def test_versions_and_delete(client, project, tmp_path):
    ds = (await upload(client, project, "customers.csv", CSV)).json()
    r = await client.post(f"/api/datasets/{ds['id']}/versions",
                          files={"file": ("customers_v2.csv", CSV + b"50,90000,1\n")})
    assert [v["version"] for v in r.json()["versions"]] == [1, 2]
    assert r.json()["versions"][1]["row_count"] == 4
    wrong = await client.post(f"/api/datasets/{ds['id']}/versions",
                              files={"file": ("x.parquet", b"nope")})
    assert wrong.status_code == 400
    old = (await client.get(f"/api/datasets/{ds['id']}/preview?version=1")).json()
    assert old["total"] == 3
    assert (await client.delete(f"/api/datasets/{ds['id']}")).status_code == 204
    assert not list(tmp_path.rglob("customers*.csv"))


async def test_rejects_unknown_and_corrupt_files(client, project, tmp_path):
    assert (await upload(client, project, "malware.exe", b"MZ")).status_code == 415
    bad = await upload(client, project, "broken.parquet", b"definitely not parquet")
    assert bad.status_code == 422
    assert not list(tmp_path.rglob("broken.parquet"))
    assert (await client.get(f"/api/projects/{project['id']}/datasets")).json() == []


async def test_filename_is_sanitized(client, project, tmp_path):
    r = await upload(client, project, "../../evil.csv", CSV)
    assert r.status_code == 201
    v = r.json()["versions"][0]
    assert v["original_filename"] == "evil.csv"
    assert all(str(tmp_path) in str(p) for p in tmp_path.rglob("evil.csv"))


async def test_overview_counts_datasets(client, workspace, project):
    await upload(client, project, "customers.csv", CSV)
    ov = (await client.get(f"/api/workspaces/{workspace['id']}/overview")).json()
    assert ov["datasets"] == 1 and ov["dataset_bytes"] == len(CSV) and ov["projects"] == 1


async def test_workspace_dataset_list(client, workspace, project):
    await upload(client, project, "customers.csv", CSV)
    listed = (await client.get(f"/api/workspaces/{workspace['id']}/datasets")).json()
    assert [d["name"] for d in listed] == ["customers"]
