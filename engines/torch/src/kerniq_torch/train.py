"""Deep learning training: data, loop, checkpoints, early stopping, evaluation, saved model."""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn import metrics as M
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset

from kerniq_api.models import ArtifactKind
from kerniq_api.runtime import Run, checkpoint_dir, experiment_dir
from kerniq_torch.build import build, init_weights
from kerniq_torch.data import ArrayDataset, TabularPrep, ZipImages, list_images, load_table

DEFAULTS = {"epochs": 20, "batch_size": 64, "optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.0, "momentum": 0.9,
            "scheduler": "none", "step_size": 10, "gamma": 0.5, "patience": 5, "grad_clip": 0.0, "mixed_precision": False,
            "num_workers": 0}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ data

def prepare(run: Run, cfg: dict, seed: int):
    """Returns (train_ds, val_ds, test_ds, input_shape, n_outputs, meta)."""
    task = cfg["task"]
    split = cfg.get("split") or {}
    test_size, val_size = float(split.get("test_size", 0.15)), float(split.get("val_size", 0.15))
    path, fmt = run.dataset_path()
    if fmt == "images":
        if task != "classification":
            raise ValueError("Image datasets train classification models")
        img = cfg.get("image") or {}
        size, channels = int(img.get("size", 64)), int(img.get("channels", 3))
        classes, members, labels = list_images(path)
        idx = np.arange(len(members))
        strat = labels if min(np.bincount(labels)) >= 3 else None
        tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=strat)
        strat2 = [labels[i] for i in tr] if strat is not None else None
        tr, va = train_test_split(tr, test_size=val_size / (1 - test_size), random_state=seed, stratify=strat2)
        aug = ZipImages(path, members, labels, size, channels, img.get("augment"))
        plain = ZipImages(path, members, labels, size, channels)
        meta = {"input": "image", "classes": classes, "image": {"size": size, "channels": channels}}
        return Subset(aug, tr), Subset(plain, va), Subset(plain, te), [channels, size, size], len(classes), meta

    df = load_table(path, fmt)
    target = cfg.get("target")
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' isn't in the data")
    df = df[df[target].notna()].reset_index(drop=True)
    features = [c for c in (cfg.get("features") or df.columns) if c != target and c in df.columns]
    X, y_raw = df[features], df[target]
    classes = None
    if task == "classification":
        classes = sorted(y_raw.astype(str).unique().tolist())
        if len(classes) < 2:
            raise ValueError("The target has only one class")
        lookup = {c: i for i, c in enumerate(classes)}
        y = y_raw.astype(str).map(lookup).to_numpy(np.int64)
        strat = y if np.bincount(y).min() >= 3 else None
    else:
        y = pd_numeric(y_raw).astype(np.float32)
        strat = None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=strat)
    strat2 = ytr if strat is not None else None
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=val_size / (1 - test_size), random_state=seed, stratify=strat2)
    prep = TabularPrep().fit(Xtr)  # fitted on training rows only
    meta = {"input": "tabular", "classes": classes, "features": features, "prep": prep, "target": target}
    if task == "regression":
        meta["y_mean"], meta["y_std"] = float(ytr.mean()), float(ytr.std() or 1.0)
        norm = lambda v: ((v - meta["y_mean"]) / meta["y_std"]).astype(np.float32)  # noqa: E731
        ytr, yva, yte = norm(ytr), norm(yva), norm(yte)
    dims = prep.transform(Xtr.head(1)).shape[1]
    return (ArrayDataset(prep.transform(Xtr), ytr), ArrayDataset(prep.transform(Xva), yva), ArrayDataset(prep.transform(Xte), yte),
            [dims], len(classes) if classes else 1, meta)


def pd_numeric(s):
    import pandas as pd

    return pd.to_numeric(s, errors="raise").to_numpy()


# ------------------------------------------------------------------ optimisation

def make_optimizer(model: nn.Module, t: dict):
    opt, lr, wd = t["optimizer"], float(t["lr"]), float(t["weight_decay"])
    if opt == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=float(t["momentum"]), weight_decay=wd)
    if opt == "rmsprop":
        return torch.optim.RMSprop(model.parameters(), lr=lr, weight_decay=wd)
    if opt == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    other = {"nadam": torch.optim.NAdam, "radam": torch.optim.RAdam, "adamax": torch.optim.Adamax,
             "adagrad": torch.optim.Adagrad, "adadelta": torch.optim.Adadelta}
    if opt in other:
        return other[opt](model.parameters(), lr=lr, weight_decay=wd)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)


class FocalLoss(nn.Module):
    """Cross-entropy that down-weights easy examples (Lin et al. 2017); helps with heavy class imbalance."""

    def __init__(self, gamma: float = 2.0, weight=None):
        super().__init__()
        self.gamma, self.weight = gamma, weight

    def forward(self, logits, y):
        ce = nn.functional.cross_entropy(logits, y, weight=self.weight, reduction="none")
        pt = torch.exp(-nn.functional.cross_entropy(logits, y, reduction="none"))
        return ((1 - pt) ** self.gamma * ce).mean()


def make_loss(task: str, t: dict, class_weights=None):
    kind = t.get("loss") or ("cross_entropy" if task == "classification" else "mse")
    if task == "classification":
        if kind == "focal":
            return FocalLoss(float(t.get("focal_gamma", 2.0)), class_weights)
        if kind != "cross_entropy":
            raise ValueError(f"{kind} isn't a classification loss")
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=float(t.get("label_smoothing", 0.0)))
    losses = {"mse": nn.MSELoss, "mae": nn.L1Loss, "huber": nn.HuberLoss}
    if kind not in losses:
        raise ValueError(f"{kind} isn't a regression loss")
    return losses[kind]()


def make_scheduler(opt, t: dict, epochs: int):
    kind = t["scheduler"]
    if kind == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=int(t["step_size"]), gamma=float(t["gamma"]))
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    if kind == "exponential":
        return torch.optim.lr_scheduler.ExponentialLR(opt, gamma=float(t["gamma"]))
    if kind == "cosine_restarts":
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=max(1, int(t["step_size"])))
    if kind == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=float(t["gamma"]), patience=max(1, int(t["patience"]) // 2))
    return None


def run_epoch(model, loader, loss_fn, task, dev, opt=None, scaler=None, grad_clip=0.0, on_batch=None):
    train = opt is not None
    model.train(train)
    total, n, correct = 0.0, 0, 0
    preds, targets = [], []
    with torch.set_grad_enabled(train):
        for i, (xb, yb) in enumerate(loader):
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=scaler is not None):
                out = model(xb)
                loss = loss_fn(out.squeeze(-1) if task == "regression" else out, yb)
            if train:
                opt.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if grad_clip:
                        scaler.unscale_(opt)
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip:
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    opt.step()
            if not math.isfinite(loss.item()):
                raise FloatingPointError("Loss became NaN or infinite. Try a lower learning rate or gradient clipping.")
            total += loss.item() * len(xb)
            n += len(xb)
            if task == "classification":
                p = out.argmax(-1)
                correct += (p == yb).sum().item()
            else:
                p = out.squeeze(-1)
            if not train:
                preds.append(p.detach().float().cpu())
                targets.append(yb.detach().float().cpu())
            if on_batch:
                on_batch(i, loss.item())
    res = {"loss": total / max(n, 1)}
    if task == "classification":
        res["accuracy"] = correct / max(n, 1)
    if not train and preds:
        res["_pred"], res["_true"] = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    return res


# ------------------------------------------------------------------ evaluation

def evaluate(model, loader, task, dev, meta) -> tuple[dict, dict]:
    model.eval()
    outs, ys = [], []
    with torch.no_grad():
        for xb, yb in loader:
            outs.append(model(xb.to(dev)).float().cpu())
            ys.append(yb)
    out, y = torch.cat(outs), torch.cat(ys).numpy()
    if task == "classification":
        proba = torch.softmax(out, -1).numpy()
        pred = proba.argmax(1)
        names = meta["classes"]
        labels = list(range(len(names)))
        m = {"accuracy": M.accuracy_score(y, pred), "f1": M.f1_score(y, pred, average="weighted", zero_division=0),
             "precision": M.precision_score(y, pred, average="weighted", zero_division=0),
             "recall": M.recall_score(y, pred, average="weighted", zero_division=0)}
        r = {"confusion_matrix": {"labels": names, "matrix": M.confusion_matrix(y, pred, labels=labels).tolist()},
             "per_class": {names[i]: {"precision": float(p), "recall": float(rc), "f1": float(f), "support": int(s)}
                           for i, (p, rc, f, s) in enumerate(zip(*M.precision_recall_fscore_support(y, pred, labels=labels, zero_division=0), strict=True))}}
        try:
            if len(names) == 2:
                m["roc_auc"] = M.roc_auc_score(y, proba[:, 1])
                fpr, tpr, _ = M.roc_curve(y, proba[:, 1])
                step = max(1, len(fpr) // 200)
                r["roc_curve"] = {"fpr": fpr[::step].tolist(), "tpr": tpr[::step].tolist()}
            elif len(set(y.tolist())) == len(names):
                m["roc_auc"] = M.roc_auc_score(y, proba, multi_class="ovr")
        except ValueError:
            pass
        return {k: float(v) for k, v in m.items()}, r
    pred = out.squeeze(-1).numpy() * meta["y_std"] + meta["y_mean"]
    y = y * meta["y_std"] + meta["y_mean"]
    mse = M.mean_squared_error(y, pred)
    idx = np.random.default_rng(0).choice(len(y), size=min(len(y), 1000), replace=False)
    return ({"mae": float(M.mean_absolute_error(y, pred)), "rmse": float(np.sqrt(mse)), "r2": float(M.r2_score(y, pred))},
            {"pred_vs_actual": {"actual": y[idx].tolist(), "predicted": pred[idx].tolist()}, "residuals": (y[idx] - pred[idx]).tolist()})


# ------------------------------------------------------------------ main

def train(run: Run) -> None:
    cfg = run.config
    task = cfg["task"]
    if task not in ("classification", "regression"):
        raise ValueError("Deep learning supports classification and regression")
    t = {**DEFAULTS, **(cfg.get("training") or {})}
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    dev = device()
    run.progress(0.01, "Loading data")
    tr_ds, va_ds, te_ds, input_shape, n_out, meta = prepare(run, cfg, seed)
    model = build(cfg["layers"], input_shape, n_out).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    init_weights(model, t.get("init", "default"))
    weights = None
    if task == "classification" and t.get("class_weight") == "balanced":
        # read labels without loading images
        labels = (np.asarray(tr_ds.dataset.labels)[tr_ds.indices] if isinstance(tr_ds, Subset) else np.asarray(tr_ds.y)).astype(int)
        counts = np.bincount(labels, minlength=n_out).astype(np.float32)
        weights = torch.tensor(len(labels) / (n_out * np.maximum(counts, 1)), dtype=torch.float32, device=dev)
    loss_fn = make_loss(task, t, weights)
    opt = make_optimizer(model, t)
    epochs = int(t["epochs"])
    sched = make_scheduler(opt, t, epochs)
    amp = bool(t["mixed_precision"]) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if amp else None
    bs, nw = int(t["batch_size"]), int(t["num_workers"])
    g = torch.Generator().manual_seed(seed)
    tr_dl = DataLoader(tr_ds, batch_size=bs, shuffle=True, generator=g, num_workers=nw, pin_memory=dev.type == "cuda", drop_last=len(tr_ds) > bs)
    va_dl = DataLoader(va_ds, batch_size=bs * 2, num_workers=nw)
    te_dl = DataLoader(te_ds, batch_size=bs * 2, num_workers=nw)

    ckpt = checkpoint_dir(run.exp)
    start, best, best_epoch, stale = 0, math.inf, -1, 0
    if (ckpt / "last.pt").exists():  # resuming a paused run
        state = torch.load(ckpt / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        if sched is not None and state.get("scheduler"):
            sched.load_state_dict(state["scheduler"])
        start, best, best_epoch, stale = state["epoch"] + 1, state["best"], state["best_epoch"], state["stale"]
        run.log("resumed_at_epoch", start, start)

    run.running(f"Training on {dev.type.upper()}, {n_params:,} parameters")
    n_batches = max(1, len(tr_dl))
    log_every = max(1, n_batches // 20)
    stopped_early = False
    for epoch in range(start, epochs):
        t0 = time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        def on_batch(i, loss, epoch=epoch):
            if i % log_every == 0:
                run.log("batch_loss", epoch * n_batches + i, loss)
            if i % max(1, n_batches // 4) == 0 and i:
                run.progress((epoch + i / n_batches) / epochs, f"Epoch {epoch + 1} of {epochs}")

        tr = run_epoch(model, tr_dl, loss_fn, task, dev, opt, scaler, float(t["grad_clip"]), on_batch)
        va = run_epoch(model, va_dl, loss_fn, task, dev)
        vals = {"train_loss": tr["loss"], "val_loss": va["loss"], "lr": opt.param_groups[0]["lr"], "epoch_seconds": time.time() - t0}
        if task == "classification":
            vals.update(train_accuracy=tr["accuracy"], val_accuracy=va["accuracy"])
        if dev.type == "cuda":
            vals["gpu_memory_mb"] = torch.cuda.max_memory_allocated() / 2**20
        run.log_many(epoch, vals)
        if sched is not None:
            sched.step(va["loss"]) if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau) else sched.step()
        improved = va["loss"] < best - 1e-6
        if improved:
            best, best_epoch, stale = va["loss"], epoch, 0
            torch.save(model.state_dict(), ckpt / "best.pt")
        else:
            stale += 1
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict() if sched else None,
                    "epoch": epoch, "best": best, "best_epoch": best_epoch, "stale": stale}, ckpt / "last.pt")
        run.progress((epoch + 1) / epochs, f"Epoch {epoch + 1} of {epochs}: val loss {va['loss']:.4f}")
        if int(t["patience"]) and stale >= int(t["patience"]):
            stopped_early = True
            break

    run.progress(0.97, "Evaluating the best epoch on the test split")
    if (ckpt / "best.pt").exists():
        model.load_state_dict(torch.load(ckpt / "best.pt", map_location=dev))
    metrics, results = {}, {}
    va_m, _ = evaluate(model, va_dl, task, dev, meta)
    te_m, te_r = evaluate(model, te_dl, task, dev, meta)
    metrics.update({f"val_{k}": v for k, v in va_m.items()})
    metrics.update({f"test_{k}": v for k, v in te_m.items()})
    metrics.update(best_epoch=best_epoch + 1, epochs_run=epoch + 1, parameters=n_params)
    results.update(te_r)
    results.update(split_sizes={"train": len(tr_ds), "validation": len(va_ds), "test": len(te_ds)}, stopped_early=stopped_early,
                   input_shape=input_shape, device=dev.type, classes=meta["classes"], features_in=meta.get("features"))

    out = experiment_dir(run.exp) / "model.pt"
    torch.save({"format": "kerniq-torch/1", "layers": cfg["layers"], "input_shape": input_shape, "n_outputs": n_out, "task": task,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "meta": meta}, out)
    run.artifact(out, ArtifactKind.model, "pt", {"input_shape": input_shape, "classes": meta["classes"], "parameters": n_params})
    run.artifact(ckpt, ArtifactKind.checkpoint, "checkpoints", {"best_epoch": best_epoch + 1})
    run.complete(metrics, results)


def load_bundle(path: Path):
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    model = build(bundle["layers"], bundle["input_shape"], bundle["n_outputs"])
    model.load_state_dict(bundle["state_dict"])
    return model.eval(), bundle


def task_handler(experiment_id: str, task_id: str = "") -> None:
    from kerniq_api.runtime import run_training

    run_training(experiment_id, task_id, train)
