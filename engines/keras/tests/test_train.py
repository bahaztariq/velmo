import uuid
from pathlib import Path

import pytest
from sqlalchemy import select

from conftest import load_experiment, make_dataset, make_experiment
from kerniq_api.models import Artifact, Experiment, ExperimentMetric, RunStatus
from kerniq_api.netspec import TEMPLATES
from kerniq_api.runtime import session
from kerniq_keras import train, worker
from kerniq_keras.build import build

MLP = TEMPLATES["mlp"]["layers"]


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


@pytest.mark.parametrize("name", list(TEMPLATES))
def test_templates_build(name):
    t = TEMPLATES[name]
    shape = [20] if t["input"] == "tabular" else [3, 32, 32]
    model = build(t["layers"], shape, 5, "classification")
    assert model.output_shape == (None, 5)


def test_tabular_classification_and_predict(project, churn):
    ds = make_dataset(project, churn)
    exp_id = make_experiment(project, ds, "classification", "mlp", framework="keras", target="churn", layers=MLP,
                             training={"epochs": 15, "lr": 3e-3, "patience": 0})
    exp = run(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    assert exp.metrics["test_accuracy"] > 0.75
    assert len(series(exp_id, "val_loss")) == 15
    out = worker.predict(artifact(exp_id, "keras").path, [{"age": 30, "plan": "basic", "usage": 1.0}])
    assert out["predictions"][0] in ("yes", "no")
    res = worker.export(str(artifact(exp_id, "keras").id), "savedmodel")
    with session() as s:
        assert Path(s.get(Artifact, uuid.UUID(res["artifact_id"])).path).stat().st_size > 0


def test_regression(project, houses):
    ds = make_dataset(project, houses)
    exp = run(make_experiment(project, ds, "regression", "mlp", framework="keras", target="price", layers=MLP,
                              training={"epochs": 60, "lr": 3e-3, "patience": 0}))
    assert exp.status == RunStatus.completed, exp.error
    assert exp.metrics["test_r2"] > 0.8


def test_image_cnn_and_predict_image(project, stripes_zip):
    import base64
    import zipfile

    ds = make_dataset(project, stripes_zip, "stripes")
    layers = [{"type": "conv2d", "params": {"filters": 8}}, {"type": "activation", "params": {"fn": "relu"}},
              {"type": "maxpool2d", "params": {"pool": 2}}, {"type": "global_avg_pool"}, {"type": "output"}]
    exp_id = make_experiment(project, ds, "classification", "cnn", framework="keras", layers=layers, image={"size": 16, "channels": 3},
                             training={"epochs": 15, "lr": 1e-2, "batch_size": 16, "patience": 0})
    exp = run(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    assert exp.metrics["test_accuracy"] >= 0.9
    with zipfile.ZipFile(stripes_zip) as z:
        name = next(n for n in z.namelist() if not n.endswith("/"))
        raw = z.read(name)
    out = worker.predict_image(artifact(exp_id, "keras").path, base64.b64encode(raw).decode())
    assert out["predictions"][0] == name.split("/")[-2]


def test_pause_and_resume(project, churn, monkeypatch):
    ds = make_dataset(project, churn)
    exp_id = make_experiment(project, ds, "classification", "mlp", framework="keras", target="churn", layers=MLP, training={"epochs": 6, "patience": 0})
    original = train.Run.progress

    def pausing(self, fraction, message=None):
        if message and message.startswith("Epoch 3 of 6:"):
            with session() as s:
                s.get(Experiment, self.id).status = RunStatus.paused
                s.commit()
        return original(self, fraction, message)

    monkeypatch.setattr(train.Run, "progress", pausing)
    assert run(exp_id).status == RunStatus.paused
    monkeypatch.setattr(train.Run, "progress", original)
    with session() as s:
        s.get(Experiment, uuid.UUID(exp_id)).status = RunStatus.queued
        s.commit()
    exp = run(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    assert series(exp_id, "resumed_at_epoch") == [3]
    assert len(series(exp_id, "train_loss")) == 6


def test_nan_fails(project, houses):
    ds = make_dataset(project, houses)
    exp = run(make_experiment(project, ds, "regression", "mlp", framework="keras", target="price", layers=MLP,
                              training={"epochs": 5, "lr": 1e6, "optimizer": "sgd"}))
    assert exp.status == RunStatus.failed and "NaN" in exp.error


NEW_LAYERS = [
    ([3, 16, 16], [{"type": "conv2d", "params": {"filters": 8}}, {"type": "residual_block", "params": {}},
                   {"type": "dropout2d", "params": {"rate": 0.1}}, {"type": "global_max_pool", "params": {}}, {"type": "output", "params": {}}]),
    ([12], [{"type": "to_sequence", "params": {}}, {"type": "conv1d", "params": {"filters": 8}}, {"type": "maxpool1d", "params": {}},
            {"type": "avgpool1d", "params": {}}, {"type": "simple_rnn", "params": {"units": 8, "return_sequences": True}},
            {"type": "attention", "params": {"heads": 2}}, {"type": "global_avg_pool", "params": {}}, {"type": "output", "params": {}}]),
]


@pytest.mark.parametrize("shape,layers", NEW_LAYERS)
def test_new_layers_match_spec_params(shape, layers):
    from kerniq_api.netspec import infer

    model = build(layers, shape, 3, "classification", init="kaiming_normal")
    assert model.output_shape == (None, 3)
    for layer, spec in zip(model.layers, infer(layers, shape, 3)["layers"], strict=True):
        out = list(layer.output.shape[1:])
        assert (out if len(out) != 3 else [out[2], out[0], out[1]]) == spec["shape"], spec["type"]
        if spec["type"] != "simple_rnn":  # the spec counts PyTorch's second recurrent bias; Keras has one
            assert sum(w.shape.num_elements() for w in layer.trainable_weights) == spec["params"], spec["type"]


@pytest.mark.parametrize("opt,sched,loss", [("nadam", "exponential", "focal"), ("adamax", "cosine_restarts", "cross_entropy"),
                                            ("adagrad", "none", "cross_entropy")])
def test_training_options(project, churn, opt, sched, loss):
    ds = make_dataset(project, churn)
    exp = run(make_experiment(project, ds, "classification", "mlp", framework="keras", target="churn", layers=MLP,
                              training={"epochs": 12, "lr": 1e-2, "patience": 0, "optimizer": opt, "scheduler": sched,
                                        "loss": loss, "class_weight": "balanced", "init": "xavier_normal"}))
    assert exp.status == RunStatus.completed, exp.error
    assert exp.metrics["test_accuracy"] > 0.7


@pytest.mark.parametrize("loss", ["mae", "huber"])
def test_regression_losses(project, houses, loss):
    ds = make_dataset(project, houses)
    exp = run(make_experiment(project, ds, "regression", "mlp", framework="keras", target="price", layers=MLP,
                              training={"epochs": 40, "lr": 3e-3, "patience": 0, "loss": loss}))
    assert exp.status == RunStatus.completed, exp.error


def test_wrong_loss_fails(project, houses):
    ds = make_dataset(project, houses)
    exp = run(make_experiment(project, ds, "regression", "mlp", framework="keras", target="price", layers=MLP,
                              training={"epochs": 2, "loss": "focal"}))
    assert exp.status == RunStatus.failed
    assert "isn't a regression loss" in exp.error


def test_jitter_and_crop_keeps_size():
    from PIL import Image

    from kerniq_keras.data import jitter_and_crop

    img = Image.new("RGB", (20, 16), (100, 120, 140))
    out = jitter_and_crop(img, {"brightness": 0.3, "contrast": 0.3, "zoom": 0.3}, [0.9, 0.1, 0.8, 0.5])
    assert out.size == (20, 16)
    assert out.getpixel((0, 0)) != (100, 120, 140)
