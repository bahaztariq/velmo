"""The generated Keras script must build the same network and train it to comparable numbers."""

import re
import subprocess
import sys

import pytest

from conftest import _tmp, load_experiment, make_dataset, make_experiment
from kerniq_api.codegen_deep import keras_script
from kerniq_api.models import RunStatus
from kerniq_api.netspec import TEMPLATES
from kerniq_keras import train

MLP = TEMPLATES["mlp"]["layers"]
SEQ = [{"type": "to_sequence", "params": {}}, {"type": "conv1d", "params": {"filters": 8, "kernel": 3}}, {"type": "batchnorm", "params": {}},
       {"type": "gru", "params": {"units": 8, "return_sequences": True, "bidirectional": True}}, {"type": "attention", "params": {"heads": 2}},
       {"type": "global_avg_pool", "params": {}}, {"type": "dense", "params": {"units": 8}}, {"type": "activation", "params": {"fn": "selu"}},
       {"type": "output", "params": {}}]
CNN = [{"type": "conv2d", "params": {"filters": 4, "kernel": 3}}, {"type": "residual_block", "params": {}}, {"type": "maxpool2d", "params": {}},
       {"type": "dropout2d", "params": {"rate": 0.1}}, {"type": "global_max_pool", "params": {}}, {"type": "output", "params": {}}]


def script_output(cfg, shape, n_out, data, name):
    path = _tmp / f"{name}.py"
    path.write_text(keras_script(cfg, shape, n_out))
    res = subprocess.run([sys.executable, str(path), str(data)], capture_output=True, text=True, timeout=600, cwd=_tmp)
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stdout


def metric(out, split, name):
    return float(re.search(rf"^{split}: .*?{name} (-?[\d.]+)", out, re.M).group(1))


def params_of(out):
    return int(re.search(r"Total params: ([\d,]+)", out).group(1).replace(",", ""))


def run_worker(project, ds, cfg):
    exp_id = make_experiment(project, ds, cfg["task"], "custom", framework="keras", **{k: v for k, v in cfg.items() if k != "task"})
    train.task_handler(exp_id, "t")
    exp = load_experiment(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    return exp


@pytest.mark.parametrize("layers,training", [
    (MLP, {"epochs": 15, "lr": 3e-3, "patience": 0}),
    (MLP, {"epochs": 15, "lr": 1e-2, "optimizer": "nadam", "scheduler": "exponential", "gamma": 0.95, "loss": "focal", "class_weight": "balanced",
           "init": "kaiming_normal", "grad_clip": 1.0, "patience": 0}),
    (SEQ, {"epochs": 8, "lr": 1e-2, "scheduler": "step", "step_size": 3, "patience": 0}),
])
def test_tabular_classification(project, churn, layers, training):
    cfg = {"task": "classification", "target": "churn", "layers": layers, "training": training, "seed": 5}
    exp = run_worker(project, make_dataset(project, churn), cfg)
    data = _tmp / "churn-codegen.csv"
    churn.to_csv(data, index=False)
    out = script_output(cfg, exp.results["input_shape"], 2, data, "keras-cls")
    assert params_of(out) == exp.metrics["parameters"]
    assert metric(out, "test", "accuracy") == pytest.approx(exp.metrics["test_accuracy"], abs=0.08)


def test_regression(project, houses):
    cfg = {"task": "regression", "target": "price", "layers": MLP, "seed": 2,
           "training": {"epochs": 40, "lr": 3e-3, "loss": "mae", "scheduler": "cosine", "optimizer": "adam", "patience": 0}}
    exp = run_worker(project, make_dataset(project, houses), cfg)
    data = _tmp / "houses-codegen.csv"
    houses.to_csv(data, index=False)
    out = script_output(cfg, exp.results["input_shape"], 1, data, "keras-reg")
    assert params_of(out) == exp.metrics["parameters"]
    assert metric(out, "test", "r2") == pytest.approx(exp.metrics["test_r2"], abs=0.1)


def test_image_cnn(project, stripes_zip):
    from kerniq_api.models import Dataset, DatasetFormat, DatasetVersion
    from kerniq_api.runtime import session

    with session() as s:
        d = Dataset(project_id=project["project"], name="stripes", format=DatasetFormat.images, created_by=project["user"])
        s.add(d)
        s.flush()
        s.add(DatasetVersion(dataset_id=d.id, version=1, original_filename="stripes.zip", storage_path=str(stripes_zip),
                             size_bytes=stripes_zip.stat().st_size, sha256="0" * 64, created_by=project["user"]))
        s.commit()
        ds = d.id
    cfg = {"task": "classification", "layers": CNN, "seed": 1, "image": {"size": 16, "channels": 1, "augment": {"vflip": True, "brightness": 0.1}},
           "training": {"epochs": 3, "batch_size": 16, "lr": 1e-2}}
    exp = run_worker(project, ds, cfg)
    out = script_output(cfg, [1, 16, 16], 2, stripes_zip, "keras-img")
    assert params_of(out) == exp.metrics["parameters"]
    assert 0 <= metric(out, "test", "accuracy") <= 1
