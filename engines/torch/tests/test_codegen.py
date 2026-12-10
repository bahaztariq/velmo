"""The generated PyTorch script must train the same network to the same numbers as the worker (CPU, same seed)."""

import re
import subprocess
import sys

import pytest

from conftest import _tmp, load_experiment, make_dataset, make_experiment
from kerniq_api.codegen_deep import torch_script
from kerniq_api.models import RunStatus
from kerniq_api.netspec import TEMPLATES
from kerniq_torch import train

MLP = TEMPLATES["mlp"]["layers"]
SEQ = [{"type": "to_sequence", "params": {}}, {"type": "conv1d", "params": {"filters": 8, "kernel": 3}}, {"type": "batchnorm", "params": {}},
       {"type": "lstm", "params": {"units": 8, "return_sequences": True, "bidirectional": True}}, {"type": "attention", "params": {"heads": 2}},
       {"type": "global_max_pool", "params": {}}, {"type": "dense", "params": {"units": 8}}, {"type": "activation", "params": {"fn": "mish"}},
       {"type": "output", "params": {}}]
CNN = [{"type": "conv2d", "params": {"filters": 4, "kernel": 3}}, {"type": "residual_block", "params": {}}, {"type": "maxpool2d", "params": {}},
       {"type": "dropout2d", "params": {"rate": 0.1}}, {"type": "global_avg_pool", "params": {}}, {"type": "output", "params": {}}]


def script_output(cfg, shape, n_out, data, name):
    path = _tmp / f"{name}.py"
    path.write_text(torch_script(cfg, shape, n_out))
    res = subprocess.run([sys.executable, str(path), str(data)], capture_output=True, text=True, timeout=600, cwd=_tmp)
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stdout


def metric(out, split, name):
    return float(re.search(rf"^{split}: .*?{name} (-?[\d.]+)", out, re.M).group(1))


def run_worker(project, df_or_path, cfg):
    ds = make_dataset(project, df_or_path) if not hasattr(df_or_path, "suffix") else df_or_path
    exp_id = make_experiment(project, ds, cfg["task"], "custom", **{k: v for k, v in cfg.items() if k != "task"})
    train.task_handler(exp_id, "t")
    exp = load_experiment(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    return exp


@pytest.mark.parametrize("layers,training", [
    (MLP, {"epochs": 6, "lr": 3e-3, "patience": 0}),
    (MLP, {"epochs": 8, "optimizer": "nadam", "scheduler": "exponential", "gamma": 0.9, "loss": "focal", "class_weight": "balanced",
           "init": "kaiming_normal", "grad_clip": 1.0, "patience": 3}),
    (SEQ, {"epochs": 4, "optimizer": "sgd", "lr": 0.05, "scheduler": "plateau", "label_smoothing": 0.1}),
])
def test_tabular_classification_matches_worker(project, churn, layers, training):
    cfg = {"task": "classification", "target": "churn", "layers": layers, "training": training, "seed": 5}
    exp = run_worker(project, churn, cfg)
    data = _tmp / "churn-codegen.csv"
    churn.to_csv(data, index=False)
    out = script_output(cfg, exp.results["input_shape"], 2, data, "torch-cls")
    assert metric(out, "test", "accuracy") == pytest.approx(exp.metrics["test_accuracy"], abs=1e-4)
    assert metric(out, "val", "f1") == pytest.approx(exp.metrics["val_f1"], abs=1e-4)


def test_regression_matches_worker(project, houses):
    cfg = {"task": "regression", "target": "price", "layers": MLP, "seed": 2,
           "training": {"epochs": 10, "lr": 3e-3, "loss": "huber", "scheduler": "cosine_restarts", "step_size": 3, "optimizer": "adamax"}}
    exp = run_worker(project, houses, cfg)
    data = _tmp / "houses-codegen.csv"
    houses.to_csv(data, index=False)
    out = script_output(cfg, exp.results["input_shape"], 1, data, "torch-reg")
    assert metric(out, "test", "rmse") == pytest.approx(exp.metrics["test_rmse"], rel=1e-4)


def test_image_cnn_matches_worker(project, stripes_zip):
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
    cfg = {"task": "classification", "layers": CNN, "seed": 1, "image": {"size": 16, "channels": 1, "augment": {"flip": True, "zoom": 0.1}},
           "training": {"epochs": 3, "batch_size": 16, "lr": 1e-2}}
    exp_id = make_experiment(project, ds, "classification", "custom", **{k: v for k, v in cfg.items() if k != "task"})
    train.task_handler(exp_id, "t")
    exp = load_experiment(exp_id)
    assert exp.status == RunStatus.completed, exp.error
    out = script_output(cfg, [1, 16, 16], 2, stripes_zip, "torch-img")
    assert metric(out, "test", "accuracy") == pytest.approx(exp.metrics["test_accuracy"], abs=1e-4)
