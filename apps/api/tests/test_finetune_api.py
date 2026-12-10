import json
import uuid

import pytest
from test_experiments import queued  # noqa: F401 - fixture

from kerniq_api import gpu, jobs
from kerniq_api.config import get_settings
from kerniq_api.models import (
    Artifact,
    ArtifactKind,
    CachedModel,
    Experiment,
    JobStatus,
    ModelSource,
    RunStatus,
)

CHAT = b"\n".join(json.dumps({"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]}).encode()
                  for i in range(20))
PREF = b"\n".join(json.dumps({"prompt": f"q{i}", "chosen": "good", "rejected": "bad"}).encode() for i in range(20))


@pytest.fixture
def sent(monkeypatch):
    calls = []
    monkeypatch.setattr(jobs.celery_app, "send_task", lambda name, args, queue: calls.append((name, args, queue)))
    return calls


@pytest.fixture
def no_gpu(monkeypatch):
    monkeypatch.setattr(gpu, "sample", lambda: None)


async def _upload(client, project, name, data):
    r = await client.post(f"/api/projects/{project['id']}/datasets", files={"file": (name, data)})
    assert r.status_code == 201, r.text
    return r.json()


async def _ready_model(db_session, user_id, params=500_000_000) -> CachedModel:
    m = CachedModel(source=ModelSource.huggingface, ref="org/tiny", path="/models/tiny", status=JobStatus.completed, created_by=user_id,
                    meta={"architectures": ["LlamaForCausalLM"], "causal_lm": True, "params": params, "context_length": 2048})
    db_session.add(m)
    await db_session.commit()
    return m


async def test_catalog(client, user):
    cat = (await client.get("/api/catalog/finetune")).json()
    assert {"sft", "dpo"} <= set(cat["methods"]) and {"lora", "qlora", "full"} <= set(cat["techniques"])
    assert cat["lora"]["r"] == 16 and "preference" in cat["formats"]


async def test_download_queues_and_rejects_duplicates(client, user, sent):
    r = await client.post("/api/models/huggingface", json={"repo_id": "Qwen/Qwen2.5-0.5B-Instruct"})
    assert r.status_code == 201, r.text
    assert r.json()["status"] == "queued"
    assert sent == [("kerniq.finetune.download", [r.json()["id"]], "finetune")]
    assert (await client.post("/api/models/huggingface", json={"repo_id": "Qwen/Qwen2.5-0.5B-Instruct"})).status_code == 409
    assert (await client.post("/api/models/huggingface", json={"repo_id": "../etc"})).status_code == 422
    assert len((await client.get("/api/models")).json()) == 1


async def test_local_import_stays_inside_the_models_folder(client, user, sent):
    root = get_settings().data_dir / "models" / "local"
    (root / "my-llm").mkdir(parents=True)
    (root / "my-llm" / "config.json").write_text("{}")
    (root / "empty").mkdir()
    assert (await client.get("/api/models/local-folders")).json()["folders"] == ["my-llm"]
    assert (await client.post("/api/models/local", json={"folder": "../../"})).status_code == 422
    assert "config.json" in (await client.post("/api/models/local", json={"folder": "empty"})).text
    r = await client.post("/api/models/local", json={"folder": "my-llm"})
    assert r.status_code == 201 and r.json()["source"] == "local"
    assert (await client.post("/api/models/local", json={"folder": "my-llm"})).status_code == 409


async def test_delete_removes_cache_files(client, user, db_session, sent):
    me = (await client.get("/api/auth/me")).json()
    m = await _ready_model(db_session, uuid.UUID(me["id"]))
    assert (await client.delete(f"/api/models/{m.id}")).status_code == 204
    assert sent == [("kerniq.finetune.remove", ["/models/tiny"], "finetune")]
    assert (await client.get("/api/models")).json() == []


async def test_preview_formats(client, project):
    ds = await _upload(client, project, "chat.jsonl", CHAT)
    url = f"/api/projects/{project['id']}/finetune/preview"
    p = (await client.post(url, json={"dataset_id": ds["id"]})).json()
    assert p["ok"] and p["format"] == "chat" and p["records"][0]["messages"][1]["content"] == "a0"
    p = (await client.post(url, json={"dataset_id": ds["id"], "method": "dpo"})).json()
    assert not p["ok"] and "chosen" in p["error"]
    pref = await _upload(client, project, "pref.jsonl", PREF)
    p = (await client.post(url, json={"dataset_id": pref["id"], "method": "dpo"})).json()
    assert p["ok"] and p["format"] == "preference"


async def test_memory_check(client, user, db_session, no_gpu):
    me = (await client.get("/api/auth/me")).json()
    m = await _ready_model(db_session, uuid.UUID(me["id"]))
    r = (await client.post("/api/finetune/check", json={"model_id": str(m.id), "technique": "lora"})).json()
    assert r["ok"] and r["estimate_gb"] > 1 and any("CPU" in w for w in r["warnings"])
    r = (await client.post("/api/finetune/check", json={"model_id": str(m.id), "technique": "qlora"})).json()
    assert not r["ok"] and "NVIDIA" in r["problems"][0]


async def test_memory_check_against_gpu(client, user, db_session, monkeypatch):
    monkeypatch.setattr(gpu, "sample", lambda: [{"name": "RTX", "memory_total_mb": 8192, "memory_used_mb": 0}])
    me = (await client.get("/api/auth/me")).json()
    m = await _ready_model(db_session, uuid.UUID(me["id"]), params=7_000_000_000)
    full = (await client.post("/api/finetune/check", json={"model_id": str(m.id), "technique": "full"})).json()
    assert not full["ok"] and "QLoRA" in full["problems"][0]
    q = (await client.post("/api/finetune/check", json={"model_id": str(m.id), "technique": "qlora", "max_length": 512})).json()
    assert q["ok"], q


def ft(ds, model_id, **cfg):
    return {"name": "ft", "framework": "finetune", "task": "x", "algorithm": "x", "dataset_id": ds["id"],
            "config": {"base_model": {"cached_model_id": str(model_id)}, "method": "sft", "technique": "lora", **cfg}}


async def test_create_resolves_model_and_queues(client, project, db_session, queued):  # noqa: F811
    me = (await client.get("/api/auth/me")).json()
    m = await _ready_model(db_session, uuid.UUID(me["id"]))
    ds = await _upload(client, project, "chat.jsonl", CHAT)
    r = await client.post(f"/api/projects/{project['id']}/experiments", json=ft(ds, m.id))
    assert r.status_code == 201, r.text
    exp = r.json()
    assert queued == [(exp["id"], "finetune")]
    assert exp["task"] == "text_generation" and exp["algorithm"] == "sft-lora"
    detail = (await client.get(f"/api/experiments/{exp['id']}")).json()
    assert detail["config"]["base_model"]["path"] == "/models/tiny"


@pytest.mark.parametrize("cfg,msg", [
    ({"method": "dpo"}, "chosen"),
    ({"technique": "magic"}, "Technique"),
    ({"training": {"optimizer": "lion"}}, "Optimizer"),
    ({"lora": {"r": 0}}, "LoRA rank"),
    ({"training": {"lr": 0}}, "Learning rate"),
])
async def test_create_validation(client, project, db_session, queued, cfg, msg):  # noqa: F811
    me = (await client.get("/api/auth/me")).json()
    m = await _ready_model(db_session, uuid.UUID(me["id"]))
    ds = await _upload(client, project, "chat.jsonl", CHAT)
    r = await client.post(f"/api/projects/{project['id']}/experiments", json=ft(ds, m.id, **cfg))
    assert r.status_code == 422 and msg in r.text, r.text
    assert queued == []


async def test_model_must_be_ready(client, project, db_session, queued):  # noqa: F811
    me = (await client.get("/api/auth/me")).json()
    m = await _ready_model(db_session, uuid.UUID(me["id"]))
    m.status = JobStatus.running
    await db_session.commit()
    ds = await _upload(client, project, "chat.jsonl", CHAT)
    r = await client.post(f"/api/projects/{project['id']}/experiments", json=ft(ds, m.id))
    assert r.status_code == 422 and "running" in r.text


async def test_chat_and_exports_route_to_the_finetune_worker(client, project, db_session, queued, monkeypatch):  # noqa: F811
    me = (await client.get("/api/auth/me")).json()
    m = await _ready_model(db_session, uuid.UUID(me["id"]))
    ds = await _upload(client, project, "chat.jsonl", CHAT)
    exp = (await client.post(f"/api/projects/{project['id']}/experiments", json=ft(ds, m.id))).json()
    url = f"/api/experiments/{exp['id']}/chat"
    assert (await client.post(url, json={"messages": [{"role": "user", "content": "hi"}]})).status_code == 409
    row = await db_session.get(Experiment, uuid.UUID(exp["id"]))
    row.status = RunStatus.completed
    art = Artifact(experiment_id=row.id, kind=ArtifactKind.model, format="hf-adapter", path="/runs/adapter", size_bytes=1,
                   meta={"base_model": "/models/tiny"})
    db_session.add(art)
    await db_session.commit()
    calls = []
    monkeypatch.setattr(jobs, "run_sync", lambda name, args, queue, timeout=90: calls.append((name, args, queue)) or
                        ({"output": "hello"} if name.endswith("generate") else {"artifact_id": str(art.id)}))
    r = await client.post(url, json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.json() == {"output": "hello"}
    assert calls[-1][1][:2] == ["/models/tiny", "/runs/adapter"] and calls[-1][2] == "finetune"
    await client.post(url, json={"messages": [{"role": "user", "content": "hi"}], "base_only": True})
    assert calls[-1][1][:2] == ["/models/tiny", None]
    r = await client.post(f"/api/artifacts/{art.id}/export", json={"format": "gguf", "outtype": "q8_0"})
    assert r.status_code == 200, r.text
    assert calls[-1] == ("kerniq.finetune.export", [str(art.id), "gguf", "q8_0"], "finetune")
    assert (await client.post(f"/api/artifacts/{art.id}/export", json={"format": "onnx"})).status_code == 422


async def test_model_folders_download_as_zip(client, project, db_session, queued, tmp_path):  # noqa: F811
    import io
    import zipfile

    me = (await client.get("/api/auth/me")).json()
    m = await _ready_model(db_session, uuid.UUID(me["id"]))
    ds = await _upload(client, project, "chat.jsonl", CHAT)
    exp = (await client.post(f"/api/projects/{project['id']}/experiments", json=ft(ds, m.id))).json()
    folder = tmp_path / "adapter"
    (folder / "sub").mkdir(parents=True)
    (folder / "adapter_config.json").write_text('{"r": 16}')
    (folder / "sub" / "w.bin").write_bytes(b"x" * 3_000_000)
    art = Artifact(experiment_id=uuid.UUID(exp["id"]), kind=ArtifactKind.model, format="hf-adapter", path=str(folder), size_bytes=1, meta={})
    db_session.add(art)
    await db_session.commit()
    r = await client.get(f"/api/artifacts/{art.id}/download")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert sorted(z.namelist()) == ["adapter_config.json", "sub/w.bin"] and len(z.read("sub/w.bin")) == 3_000_000
