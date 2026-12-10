import uuid
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import select

from conftest import load_experiment, make_dataset, make_experiment
from kerniq_api.models import Artifact, Experiment, ExperimentMetric, RunStatus
from kerniq_api.netspec import TEMPLATES
from kerniq_api.runtime import session
from kerniq_torch import train, worker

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


def test_tabular_classification(project, churn):
    ds = make_dataset(project, churn)
    exp_id = make_experiment(project, ds, "classification", "mlp", target="churn", layers=MLP, training={"epochs": 15, "lr": 3e-3, "patience": 0})
    exp = run(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    assert exp.metrics["test_accuracy"] > 0.75
    losses = series(exp_id, "train_loss")
    assert len(losses) == 15 and losses[-1] < losses[0]
    assert exp.results["confusion_matrix"]["labels"] == ["no", "yes"]
    out = worker.predict(artifact(exp_id, "pt").path, [{"age": 30, "plan": "basic", "usage": 1.0}, {"age": None, "plan": "zzz", "usage": 9.0}])
    assert set(out["predictions"]) <= {"yes", "no"}


def test_tabular_regression(project, houses):
    ds = make_dataset(project, houses)
    exp = run(make_experiment(project, ds, "regression", "mlp", target="price", layers=MLP, training={"epochs": 60, "lr": 3e-3, "patience": 0}))
    assert exp.status == RunStatus.completed, exp.error
    assert exp.metrics["test_r2"] > 0.8


def test_image_cnn(project, stripes_zip):
    ds = make_dataset(project, stripes_zip, "stripes")
    layers = [{"type": "conv2d", "params": {"filters": 8}}, {"type": "activation", "params": {"fn": "relu"}},
              {"type": "maxpool2d", "params": {"pool": 2}}, {"type": "global_avg_pool"}, {"type": "output"}]
    exp_id = make_experiment(project, ds, "classification", "cnn", layers=layers, image={"size": 16, "channels": 3, "augment": {"flip": False}},
                             training={"epochs": 12, "lr": 1e-2, "batch_size": 16, "patience": 0})
    exp = run(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    assert exp.metrics["test_accuracy"] >= 0.9
    import base64
    import io

    from PIL import Image
    a = np.zeros((16, 16), np.uint8)
    a[::2, :] = 255
    buf = io.BytesIO()
    Image.fromarray(a).convert("RGB").save(buf, "PNG")
    out = worker.predict_image(artifact(exp_id, "pt").path, base64.b64encode(buf.getvalue()).decode())
    assert out["predictions"] == ["horizontal"]


def test_early_stopping(project, churn):
    ds = make_dataset(project, churn)
    exp = run(make_experiment(project, ds, "classification", "mlp", target="churn", layers=MLP,
                              training={"epochs": 200, "lr": 1e-2, "patience": 3}))
    assert exp.status == RunStatus.completed
    assert exp.results["stopped_early"] is True and exp.metrics["epochs_run"] < 200


@pytest.mark.parametrize("fmt", ["torchscript", "onnx", "safetensors"])
def test_exports(project, churn, fmt):
    import torch

    ds = make_dataset(project, churn)
    exp_id = make_experiment(project, ds, "classification", "mlp", target="churn", layers=MLP, training={"epochs": 2})
    run(exp_id)
    pt = artifact(exp_id, "pt")
    res = worker.export(str(pt.id), fmt)
    with session() as s:
        out = Path(s.get(Artifact, uuid.UUID(res["artifact_id"])).path)
    model, bundle = train.load_bundle(Path(pt.path))
    x = torch.randn(4, *bundle["input_shape"])
    want = model(x).detach().numpy()
    if fmt == "torchscript":
        got = torch.jit.load(str(out))(x).detach().numpy()
    elif fmt == "onnx":
        import onnxruntime as ort
        sess = ort.InferenceSession(str(out))
        got = sess.run(None, {"input": x.numpy()})[0]
    else:
        from safetensors.torch import load_file
        model.load_state_dict(load_file(str(out)))
        got = model(x).detach().numpy()
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)


def test_nan_loss_fails_honestly(project, houses):
    ds = make_dataset(project, houses)
    exp = run(make_experiment(project, ds, "regression", "mlp", target="price", layers=MLP,
                              training={"epochs": 5, "lr": 1e6, "optimizer": "sgd", "momentum": 0.99}))
    assert exp.status == RunStatus.failed
    assert "NaN" in exp.error and exp.metrics == {}


def test_bad_spec_fails(project, churn):
    ds = make_dataset(project, churn)
    exp = run(make_experiment(project, ds, "classification", "x", target="churn", layers=[{"type": "conv2d"}, {"type": "output"}]))
    assert exp.status == RunStatus.failed and "image-shaped" in exp.error


def test_pause_and_resume(project, churn, monkeypatch):
    ds = make_dataset(project, churn)
    exp_id = make_experiment(project, ds, "classification", "mlp", target="churn", layers=MLP, training={"epochs": 6, "patience": 0})
    # Pause after the third epoch's checkpoint is written.
    original = train.Run.progress
    def pausing(self, fraction, message=None):
        if message and message.startswith("Epoch 3 of 6:"):
            with session() as s:
                s.get(Experiment, self.id).status = RunStatus.paused
                s.commit()
        return original(self, fraction, message)
    monkeypatch.setattr(train.Run, "progress", pausing)
    exp = run(exp_id)
    assert exp.status == RunStatus.paused
    assert len(series(exp_id, "train_loss")) == 3
    monkeypatch.setattr(train.Run, "progress", original)
    with session() as s:
        s.get(Experiment, uuid.UUID(exp_id)).status = RunStatus.queued
        s.commit()
    exp = run(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    assert series(exp_id, "resumed_at_epoch") == [3]
    assert len(series(exp_id, "train_loss")) == 6


@pytest.mark.parametrize("training", [
    {"optimizer": "nadam", "scheduler": "exponential", "gamma": 0.9, "loss": "focal", "class_weight": "balanced", "init": "kaiming_normal"},
    {"optimizer": "radam", "lr": 3e-3, "scheduler": "cosine_restarts", "step_size": 3, "init": "xavier_uniform", "epochs": 15},
    {"optimizer": "adagrad", "lr": 0.05},
])
def test_training_options(project, churn, training):
    ds = make_dataset(project, churn)
    exp = run(make_experiment(project, ds, "classification", "mlp", target="churn", layers=MLP, training={"epochs": 6, "patience": 0} | training))
    assert exp.status == RunStatus.completed, exp.error
    assert exp.metrics["test_accuracy"] > 0.6


@pytest.mark.parametrize("loss", ["mae", "huber"])
def test_regression_losses(project, houses, loss):
    ds = make_dataset(project, houses)
    exp = run(make_experiment(project, ds, "regression", "mlp", target="price", layers=MLP, training={"epochs": 30, "lr": 3e-3, "patience": 0, "loss": loss}))
    assert exp.status == RunStatus.completed, exp.error
    assert exp.metrics["test_r2"] > 0.7


def test_wrong_loss_for_task_fails_clearly(project, houses):
    ds = make_dataset(project, houses)
    exp = run(make_experiment(project, ds, "regression", "mlp", target="price", layers=MLP, training={"epochs": 1, "loss": "focal"}))
    assert exp.status == RunStatus.failed and "isn't a regression loss" in exp.error


def test_image_augmentations(project, stripes_zip):
    ds = make_dataset(project, stripes_zip, "stripes")
    layers = [{"type": "conv2d", "params": {"filters": 8}}, {"type": "activation"}, {"type": "global_avg_pool"}, {"type": "output"}]
    aug = {"flip": True, "vflip": True, "rotate": 10, "brightness": 0.2, "contrast": 0.2, "zoom": 0.1}
    exp = run(make_experiment(project, ds, "classification", "cnn", layers=layers, image={"size": 16, "channels": 3, "augment": aug},
                              training={"epochs": 3, "batch_size": 16, "patience": 0}))
    assert exp.status == RunStatus.completed, exp.error
