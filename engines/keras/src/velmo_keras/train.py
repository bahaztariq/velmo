"""Keras training with live metrics, checkpoints, early stopping, pause/resume and honest failures."""

from __future__ import annotations

import json
import math
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402
import numpy as np  # noqa: E402
from sklearn import metrics as M  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from velmo_api.models import ArtifactKind  # noqa: E402
from velmo_api.runtime import Run, checkpoint_dir, experiment_dir  # noqa: E402
from velmo_keras.build import build  # noqa: E402
from velmo_keras.data import TabularPrep, ZipBatches, list_images, load_table  # noqa: E402

DEFAULTS = {"epochs": 20, "batch_size": 64, "optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.0, "momentum": 0.9,
            "scheduler": "none", "step_size": 10, "gamma": 0.5, "patience": 5, "grad_clip": 0.0}


def optimizer(t: dict, steps_per_epoch: int):
    lr = float(t["lr"])
    if t["scheduler"] == "cosine":
        lr = keras.optimizers.schedules.CosineDecay(lr, decay_steps=max(1, int(t["epochs"]) * steps_per_epoch))
    elif t["scheduler"] == "cosine_restarts":
        lr = keras.optimizers.schedules.CosineDecayRestarts(lr, first_decay_steps=max(1, int(t["step_size"]) * steps_per_epoch))
    elif t["scheduler"] == "exponential":
        lr = keras.optimizers.schedules.ExponentialDecay(lr, decay_steps=max(1, steps_per_epoch), decay_rate=float(t["gamma"]))
    clip = {"clipnorm": float(t["grad_clip"])} if float(t["grad_clip"]) else {}
    wd = float(t["weight_decay"]) or None
    kind = t["optimizer"]
    if kind == "sgd":
        return keras.optimizers.SGD(lr, momentum=float(t["momentum"]), weight_decay=wd, **clip)
    if kind == "rmsprop":
        return keras.optimizers.RMSprop(lr, weight_decay=wd, **clip)
    if kind == "adam":
        return keras.optimizers.Adam(lr, weight_decay=wd, **clip)
    other = {"nadam": keras.optimizers.Nadam, "adamax": keras.optimizers.Adamax, "adagrad": keras.optimizers.Adagrad,
             "adadelta": keras.optimizers.Adadelta}
    if kind in other:
        return other[kind](lr, weight_decay=wd, **clip)
    if kind == "radam":
        raise ValueError("RAdam is available with PyTorch; pick another optimizer for Keras")
    return keras.optimizers.AdamW(lr, weight_decay=float(t["weight_decay"]) or 0.004, **clip)


@keras.saving.register_keras_serializable(package="kerniq")  # saved models refer to it by this name
def sparse_focal(y_true, logits, gamma: float = 2.0):
    """Focal loss on integer labels and logits (Lin et al. 2017)."""
    ce = keras.losses.sparse_categorical_crossentropy(y_true, logits, from_logits=True)
    return keras.ops.power(1.0 - keras.ops.exp(-ce), gamma) * ce


def make_loss(task: str, t: dict):
    kind = t.get("loss") or ("cross_entropy" if task == "classification" else "mse")
    if task == "classification":
        if kind == "focal":
            return sparse_focal
        if kind != "cross_entropy":
            raise ValueError(f"{kind} isn't a classification loss")
        return keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    losses = {"mse": keras.losses.MeanSquaredError, "mae": keras.losses.MeanAbsoluteError, "huber": keras.losses.Huber}
    if kind not in losses:
        raise ValueError(f"{kind} isn't a regression loss")
    return losses[kind]()


class Live(keras.callbacks.Callback):
    """Streams metrics to Velmo, saves resumable state, and stops cleanly on pause/cancel or NaN."""

    def __init__(self, run: Run, epochs: int, steps: int, ckpt):
        super().__init__()
        self.run, self.epochs, self.steps, self.ckpt = run, epochs, steps, ckpt
        self.every = max(1, steps // 20)
        self.t0 = time.time()
        self.best = math.inf

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch, self.t0 = epoch, time.time()

    def on_train_batch_end(self, batch, logs=None):
        loss = float((logs or {}).get("loss", 0.0))
        if not math.isfinite(loss):
            raise FloatingPointError("Loss became NaN or infinite. Try a lower learning rate or gradient clipping.")
        if batch % self.every == 0:
            self.run.log("batch_loss", self.epoch * self.steps + batch, loss)
        if batch and batch % max(1, self.steps // 4) == 0:
            self.run.progress((self.epoch + batch / self.steps) / self.epochs, f"Epoch {self.epoch + 1} of {self.epochs}")

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        vals = {"train_loss": logs["loss"], "val_loss": logs["val_loss"], "epoch_seconds": time.time() - self.t0,
                "lr": float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))}
        if "accuracy" in logs:
            vals.update(train_accuracy=logs["accuracy"], val_accuracy=logs["val_accuracy"])
        self.run.log_many(epoch, vals)
        if logs["val_loss"] < self.best:
            self.best = logs["val_loss"]
            self.model.save(self.ckpt / "best.keras")
        self.model.save(self.ckpt / "last.keras")
        (self.ckpt / "state.json").write_text(json.dumps({"epoch": epoch, "best": self.best}))
        self.run.progress((epoch + 1) / self.epochs, f"Epoch {epoch + 1} of {self.epochs}: val loss {logs['val_loss']:.4f}")


def prepare(run: Run, cfg: dict, seed: int, bs: int):
    task = cfg["task"]
    split = cfg.get("split") or {}
    test_size, val_size = float(split.get("test_size", 0.15)), float(split.get("val_size", 0.15))
    path, fmt = run.dataset_path()
    if fmt == "images":
        if task != "classification":
            raise ValueError("Image datasets train classification models")
        img = cfg.get("image") or {}
        size, ch = int(img.get("size", 64)), int(img.get("channels", 3))
        classes, members, labels = list_images(path)
        idx = np.arange(len(members))
        strat = labels if min(np.bincount(labels)) >= 3 else None
        tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=strat)
        tr, va = train_test_split(tr, test_size=val_size / (1 - test_size), random_state=seed,
                                  stratify=[labels[i] for i in tr] if strat is not None else None)
        pick = lambda ix: ([members[i] for i in ix], [labels[i] for i in ix])  # noqa: E731
        mk = lambda ix, **kw: ZipBatches(path, *pick(ix), size, ch, bs, **kw)  # noqa: E731
        meta = {"input": "image", "classes": classes, "image": {"size": size, "channels": ch}}
        return mk(tr, shuffle=True, augment=img.get("augment"), seed=seed), mk(va), mk(te), [ch, size, size], len(classes), meta, len(tr)
    df = load_table(path, fmt)
    target = cfg.get("target")
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' isn't in the data")
    df = df[df[target].notna()].reset_index(drop=True)
    features = [c for c in (cfg.get("features") or df.columns) if c != target and c in df.columns]
    X, yr = df[features], df[target]
    classes = None
    if task == "classification":
        classes = sorted(yr.astype(str).unique().tolist())
        if len(classes) < 2:
            raise ValueError("The target has only one class")
        y = yr.astype(str).map({c: i for i, c in enumerate(classes)}).to_numpy(np.int64)
        strat = y if np.bincount(y).min() >= 3 else None
    else:
        import pandas as pd

        y, strat = pd.to_numeric(yr, errors="raise").to_numpy(np.float32), None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=strat)
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=val_size / (1 - test_size), random_state=seed,
                                          stratify=ytr if strat is not None else None)
    prep = TabularPrep().fit(Xtr)
    meta = {"input": "tabular", "classes": classes, "features": features, "target": target, "prep": prep}
    if task == "regression":
        meta["y_mean"], meta["y_std"] = float(ytr.mean()), float(ytr.std() or 1.0)
        ytr, yva, yte = ((v - meta["y_mean"]) / meta["y_std"] for v in (ytr, yva, yte))
    T = prep.transform
    return (T(Xtr), ytr), (T(Xva), yva), (T(Xte), yte), [T(Xtr.head(1)).shape[1]], len(classes) if classes else 1, meta, len(Xtr)


def _predict(model, data):
    if isinstance(data, tuple):
        return model.predict(data[0], verbose=0), data[1]
    outs, ys = [], []
    for i in range(len(data)):
        xb, yb = data[i]
        outs.append(model.predict_on_batch(xb))
        ys.append(yb)
    return np.concatenate(outs), np.concatenate(ys)


def evaluate(model, data, task, meta):
    out, y = _predict(model, data)
    if task == "classification":
        proba = keras.ops.convert_to_numpy(keras.ops.softmax(out, axis=-1))
        pred = proba.argmax(1)
        names = meta["classes"]
        labels = list(range(len(names)))
        m = {"accuracy": M.accuracy_score(y, pred), "f1": M.f1_score(y, pred, average="weighted", zero_division=0)}
        r = {"confusion_matrix": {"labels": names, "matrix": M.confusion_matrix(y, pred, labels=labels).tolist()}}
        if len(names) == 2 and len(set(y.tolist())) == 2:
            m["roc_auc"] = M.roc_auc_score(y, proba[:, 1])
        return {k: float(v) for k, v in m.items()}, r
    pred = out.squeeze(-1) * meta["y_std"] + meta["y_mean"]
    y = y * meta["y_std"] + meta["y_mean"]
    idx = np.random.default_rng(0).choice(len(y), size=min(len(y), 1000), replace=False)
    return ({"mae": float(M.mean_absolute_error(y, pred)), "rmse": float(np.sqrt(M.mean_squared_error(y, pred))), "r2": float(M.r2_score(y, pred))},
            {"pred_vs_actual": {"actual": y[idx].tolist(), "predicted": pred[idx].tolist()}, "residuals": (y[idx] - pred[idx]).tolist()})


def train(run: Run) -> None:
    import pickle

    cfg = run.config
    task = cfg["task"]
    if task not in ("classification", "regression"):
        raise ValueError("Deep learning supports classification and regression")
    t = {**DEFAULTS, **(cfg.get("training") or {})}
    seed = int(cfg.get("seed", 42))
    keras.utils.set_random_seed(seed)
    bs, epochs = int(t["batch_size"]), int(t["epochs"])
    run.progress(0.01, "Loading data")
    tr, va, te, input_shape, n_out, meta, n_train = prepare(run, cfg, seed, bs)
    steps = len(tr) if not isinstance(tr, tuple) else math.ceil(len(tr[0]) / bs)
    ckpt = checkpoint_dir(run.exp)
    start = 0
    if (ckpt / "last.keras").exists() and (ckpt / "state.json").exists():
        model = keras.models.load_model(ckpt / "last.keras")
        start = json.loads((ckpt / "state.json").read_text())["epoch"] + 1
        run.log("resumed_at_epoch", start, start)
    else:
        model = build(cfg["layers"], input_shape, n_out, task, t.get("init", "default"))
        model.compile(optimizer=optimizer(t, steps), loss=make_loss(task, t), metrics=["accuracy"] if task == "classification" else [])
    gpus = len(__import__("tensorflow").config.list_physical_devices("GPU"))
    run.running(f"Training on {'GPU' if gpus else 'CPU'}, {model.count_params():,} parameters")
    live = Live(run, epochs, steps, ckpt)
    callbacks: list = [live]
    if int(t["patience"]):
        callbacks.append(keras.callbacks.EarlyStopping(patience=int(t["patience"]), restore_best_weights=True))
    if t["scheduler"] == "step":
        callbacks.append(keras.callbacks.LearningRateScheduler(lambda e, lr: float(t["lr"]) * float(t["gamma"]) ** (e // int(t["step_size"]))))
    elif t["scheduler"] == "plateau":
        callbacks.append(keras.callbacks.ReduceLROnPlateau(factor=float(t["gamma"]), patience=max(1, int(t["patience"]) // 2)))
    fit_args = dict(x=tr[0], y=tr[1], batch_size=bs, validation_data=va, shuffle=True) if isinstance(tr, tuple) else dict(x=tr, validation_data=va)
    if task == "classification" and t.get("class_weight") == "balanced":
        labels = np.asarray(tr[1] if isinstance(tr, tuple) else tr.labels).astype(int)
        counts = np.bincount(labels, minlength=n_out)
        fit_args["class_weight"] = {i: float(len(labels) / (n_out * max(c, 1))) for i, c in enumerate(counts)}
    hist = model.fit(epochs=epochs, initial_epoch=start, callbacks=callbacks, verbose=0, **fit_args)
    run.progress(0.97, "Evaluating on the test split")
    if (ckpt / "best.keras").exists():
        model = keras.models.load_model(ckpt / "best.keras")
    va_m, _ = evaluate(model, va, task, meta)
    te_m, te_r = evaluate(model, te, task, meta)
    epochs_run = start + len(hist.history.get("loss", []))
    metrics = {**{f"val_{k}": v for k, v in va_m.items()}, **{f"test_{k}": v for k, v in te_m.items()},
               "epochs_run": epochs_run, "parameters": model.count_params()}
    results = {**te_r, "split_sizes": {"train": n_train, "validation": len(va[0]) if isinstance(va, tuple) else len(va.members),
                                       "test": len(te[0]) if isinstance(te, tuple) else len(te.members)},
               "stopped_early": epochs_run < epochs, "input_shape": input_shape, "classes": meta["classes"], "features_in": meta.get("features"),
               "device": "gpu" if gpus else "cpu"}
    out = experiment_dir(run.exp)
    model.save(out / "model.keras")
    (out / "velmo_meta.pkl").write_bytes(pickle.dumps({"task": task, "input_shape": input_shape, "layers": cfg["layers"], "meta": meta}))
    run.artifact(out / "model.keras", ArtifactKind.model, "keras", {"input_shape": input_shape, "classes": meta["classes"]})
    run.complete(metrics, results)


def task_handler(experiment_id: str, task_id: str = "") -> None:
    from velmo_api.runtime import run_training

    run_training(experiment_id, task_id, train)
