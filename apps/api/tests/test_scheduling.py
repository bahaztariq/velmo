import pytest

from kerniq_api import scheduling

GPUS = [{"index": 0, "name": "A", "memory_total_mb": 24576, "memory_used_mb": 20480},
        {"index": 1, "name": "B", "memory_total_mb": 24576, "memory_used_mb": 4096}]


def test_auto_picks_most_free_memory():
    value, why = scheduling.choose(GPUS)
    assert value == "1" and "most free" in why


def test_explicit_gpu_and_cpu():
    assert scheduling.choose(GPUS, "0")[0] == "0"
    assert scheduling.choose(GPUS, "cpu")[0] == ""
    assert scheduling.choose(None)[0] == ""
    with pytest.raises(ValueError, match="doesn't exist"):
        scheduling.choose(GPUS, "7")
    with pytest.raises(ValueError, match="no NVIDIA GPU"):
        scheduling.choose(None, "0")


def test_waits_when_memory_is_short():
    value, why = scheduling.choose(GPUS, "auto", min_free_gb=30)
    assert value is None and "Waiting" in why
    assert scheduling.choose(GPUS, "auto", min_free_gb=18)[0] == "1"
    assert scheduling.choose(GPUS, "0", min_free_gb=8)[0] is None


def test_place_waits_then_runs(monkeypatch):
    samples = iter([[{**GPUS[1], "memory_used_mb": 24000}], [GPUS[1]]])
    monkeypatch.setattr(scheduling.gpu, "sample", lambda: next(samples))
    monkeypatch.setattr(scheduling, "_has_smi", lambda: True)
    monkeypatch.setattr(scheduling, "WAIT_POLL_S", 0)
    progress = []

    class R:
        def __init__(self):
            self.config = {"resources": {"min_free_gb": 10}}

        def progress(self, f, m):
            progress.append(m)

    placed = scheduling.place(R())
    assert placed["device"] == "cuda:1" and len(progress) == 1 and "Waiting" in progress[0]


async def test_resources_are_checked(client, project):
    from test_experiments import CSV, body

    ds = (await client.post(f"/api/projects/{project['id']}/datasets", files={"file": ("c.csv", CSV)})).json()
    b = body(ds, resources={"device": "gpu0"})
    r = await client.post(f"/api/projects/{project['id']}/experiments?launch=false", json=b)
    assert r.status_code == 422 and "Device" in r.text
    b = body(ds, resources={"device": "1", "min_free_gb": 8})
    assert (await client.post(f"/api/projects/{project['id']}/experiments?launch=false", json=b)).status_code == 201
