import uuid

import pytest
from sqlalchemy import select

from conftest import QA, load_experiment, make_dataset, make_experiment
from kerniq_api.models import Artifact, ExperimentMetric, RunStatus
from kerniq_api.runtime import session
from kerniq_finetune import train, worker

CHAT = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]} for q, a in QA]
FAST = {"epochs": 3, "lr": 5e-3, "batch_size": 4, "grad_accum": 1, "max_length": 64, "logging_steps": 1, "save_steps": 4, "warmup_ratio": 0.0}


def run(exp_id):
    train.task_handler(exp_id, "t")
    return load_experiment(exp_id)


def series(exp_id, name):
    with session() as s:
        return [m.value for m in s.scalars(select(ExperimentMetric).where(ExperimentMetric.experiment_id == uuid.UUID(exp_id),
                                                                         ExperimentMetric.name == name).order_by(ExperimentMetric.step))]


def artifact(exp_id, fmt):
    with session() as s:
        return s.scalar(select(Artifact).where(Artifact.experiment_id == uuid.UUID(exp_id), Artifact.format == fmt))


def test_lora_sft_learns_and_saves_adapter(project, tiny_model):
    exp_id = make_experiment(project, make_dataset(project, CHAT), method="sft", technique="lora", base_model={"path": str(tiny_model)},
                             lora={"r": 8, "alpha": 16}, data={"eval_size": 0.2}, training=FAST)
    exp = run(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    losses = series(exp_id, "train_loss")
    assert len(losses) >= 5 and losses[-1] < losses[0]
    assert exp.metrics["trainable_parameters"] < exp.metrics["total_parameters"] / 2
    assert exp.metrics["eval_perplexity"] > 1 and exp.results["format_used"] == "chat"
    assert len(exp.results["samples"]) == 3
    a = artifact(exp_id, "hf-adapter")
    assert a and (a.path.endswith("adapter")) and a.size_bytes > 0
    # chat with it, then merge and export
    out = worker.generate(str(tiny_model), a.path, [{"role": "user", "content": "Name a fruit."}], 8, 0.0)
    assert isinstance(out["output"], str)
    res = worker.export(str(a.id), "merged")
    assert artifact(exp_id, "merged") is not None and res["format"] == "merged"


def test_full_finetune_alpaca(project, tiny_model):
    rows = [{"instruction": q, "input": "", "output": a} for q, a in QA]
    exp = run(make_experiment(project, make_dataset(project, rows), method="sft", technique="full", base_model={"path": str(tiny_model)},
                              data={"eval_size": 0}, training={**FAST, "epochs": 2}))
    assert exp.status == RunStatus.completed, exp.error
    assert exp.results["format_used"] == "alpaca" and exp.metrics["trainable_parameters"] == exp.metrics["total_parameters"]


def test_dpo_with_lora(project, tiny_model):
    rows = [{"prompt": q, "chosen": a, "rejected": "I don't know."} for q, a in QA]
    exp_id = make_experiment(project, make_dataset(project, rows), method="dpo", technique="lora", base_model={"path": str(tiny_model)},
                             data={"eval_size": 0.25}, training={**FAST, "lr": 1e-3, "beta": 0.1})
    exp = run(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    assert series(exp_id, "reward_margin")
    assert "eval_reward_accuracy" in exp.metrics


def test_qlora_needs_gpu(project, tiny_model):
    exp = run(make_experiment(project, make_dataset(project, CHAT), technique="qlora", base_model={"path": str(tiny_model)}, training=FAST))
    assert exp.status == RunStatus.failed and "NVIDIA GPU" in exp.error


def test_missing_model_and_bad_data_fail_clearly(project, tiny_model):
    exp = run(make_experiment(project, make_dataset(project, CHAT), base_model={"path": "/nowhere"}))
    assert exp.status == RunStatus.failed and "isn't on this server" in exp.error
    exp = run(make_experiment(project, make_dataset(project, [{"a": 1}]), base_model={"path": str(tiny_model)}))
    assert exp.status == RunStatus.failed and "Couldn't tell the format" in exp.error


def test_pause_and_resume(project, tiny_model, monkeypatch):
    from kerniq_api.models import Experiment

    exp_id = make_experiment(project, make_dataset(project, CHAT), base_model={"path": str(tiny_model)}, data={"eval_size": 0},
                             training={**FAST, "epochs": 4, "save_steps": 100})
    calls = {"n": 0}
    real = train.Run.progress

    def pause_once(self, fraction, message=None):
        calls["n"] += 1
        if calls["n"] == 5:  # the user presses Pause during step 4
            with session() as s:
                s.get(Experiment, uuid.UUID(exp_id)).status = RunStatus.paused
                s.commit()
        return real(self, fraction, message)

    monkeypatch.setattr(train.Run, "progress", pause_once)
    exp = run(exp_id)
    assert exp.status == RunStatus.paused, exp.error
    monkeypatch.setattr(train.Run, "progress", real)
    with session() as s:
        s.get(Experiment, uuid.UUID(exp_id)).status = RunStatus.queued
        s.commit()
    exp = run(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    assert series(exp_id, "resumed_at_step")


@pytest.mark.parametrize("fmt", ["text"])
def test_plain_text(project, tiny_model, fmt):
    rows = [{"text": f"{q} {a}"} for q, a in QA]
    exp = run(make_experiment(project, make_dataset(project, rows), base_model={"path": str(tiny_model)}, data={"eval_size": 0.2},
                              training={**FAST, "packing": True, "epochs": 1}))
    assert exp.status == RunStatus.completed, exp.error
    assert exp.results["samples"] == []  # no prompts to sample from plain text
