"""Standalone PyTorch and Keras scripts for a visual-builder network.

Each script holds the model written out layer by layer (sizes worked out with
the same shape inference the builder shows), the data preparation the worker
uses (split first, preprocessing fitted on training rows only), and a plain
training loop with the chosen optimizer, schedule, loss, class weights and
early stopping. Pure string building: no ML imports in the API.
"""

from __future__ import annotations

from kerniq_api.netspec import infer


def _r(v) -> str:
    return repr(v)


def _training(cfg: dict) -> dict:
    t = {"epochs": 20, "batch_size": 64, "optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.0, "momentum": 0.9, "scheduler": "none",
         "step_size": 10, "gamma": 0.5, "patience": 5, "grad_clip": 0.0, "label_smoothing": 0.0, "init": "default", "class_weight": "none"}
    t.update({k: v for k, v in (cfg.get("training") or {}).items() if v is not None})
    return t


def _shapes(cfg: dict, input_shape: list[int], n_out: int) -> list[list[int]]:
    return [info["shape"] for info in infer(cfg["layers"], input_shape, n_out)["layers"]]


TABULAR_PREP = '''
class TabularPrep:
    """Median imputation, one-hot for the 50 most common values, standard scaling. Fit on training rows only."""

    def fit(self, df):
        self.numeric = df.select_dtypes(include="number").columns.tolist()
        self.categories = {c: df[c].astype(str).value_counts().index[:50].tolist() for c in df.columns if c not in self.numeric}
        self.medians = {c: float(df[c].median()) if df[c].notna().any() else 0.0 for c in self.numeric}
        raw = self._raw(df)
        self.mean, self.std = raw.mean(axis=0), raw.std(axis=0)
        self.std[self.std == 0] = 1.0
        return self

    def _raw(self, df):
        parts = [pd.to_numeric(df[c], errors="coerce").fillna(self.medians[c]).to_numpy(float)[:, None] for c in self.numeric]
        for c, cats in self.categories.items():
            v = df[c].astype(str).to_numpy()
            parts.append(np.stack([(v == k).astype(float) for k in cats], axis=1) if cats else np.zeros((len(df), 0)))
        return np.concatenate(parts, axis=1) if parts else np.zeros((len(df), 0))

    def transform(self, df):
        return ((self._raw(df) - self.mean) / self.std).astype(np.float32)
'''

TABULAR_LOAD = '''
df = pd.read_parquet(DATA) if DATA.endswith(".parquet") else pd.read_csv(DATA, sep="\\t" if DATA.endswith(".tsv") else ",")
df = df[df[TARGET].notna()].reset_index(drop=True)
features = {features}
X, y_raw = df[features], df[TARGET]
'''

LIST_IMAGES = '''
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


def list_images(zip_path):
    """Class = the folder each image sits in."""
    members, raw = [], []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            p = PurePosixPath(info.filename)
            if info.is_dir() or p.name.startswith(".") or "__MACOSX" in p.parts or p.suffix.lower() not in IMAGE_EXT or not p.parent.name:
                continue
            members.append(info.filename)
            raw.append(p.parent.name)
    classes = sorted(set(raw))
    return classes, members, [classes.index(c) for c in raw]


def jitter_and_crop(img, augment, r):
    if augment.get("brightness"):
        img = ImageEnhance.Brightness(img).enhance(1 + (r[0] * 2 - 1) * float(augment["brightness"]))
    if augment.get("contrast"):
        img = ImageEnhance.Contrast(img).enhance(1 + (r[1] * 2 - 1) * float(augment["contrast"]))
    if augment.get("zoom"):
        w, h = img.size
        scale = 1 - r[2] * float(augment["zoom"])
        cw, ch = max(1, int(w * scale)), max(1, int(h * scale))
        x0, y0 = int((w - cw) * r[3]), int((h - ch) * r[2])
        img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h))
    return img
'''


def _split_code(task: str, image: bool, split: dict) -> str:
    test, val = float(split.get("test_size", 0.15)), float(split.get("val_size", 0.15))
    if image:
        return (f"idx = np.arange(len(members))\nstrat = labels if min(np.bincount(labels)) >= 3 else None\n"
                f"tr, te = train_test_split(idx, test_size={test!r}, random_state=SEED, stratify=strat)\n"
                f"tr, va = train_test_split(tr, test_size={val!r} / (1 - {test!r}), random_state=SEED, "
                "stratify=[labels[i] for i in tr] if strat is not None else None)\n")
    s = ""
    if task == "classification":
        s += ("classes = sorted(y_raw.astype(str).unique().tolist())\ny = y_raw.astype(str).map({c: i for i, c in enumerate(classes)}).to_numpy(np.int64)\n"
              "strat = y if np.bincount(y).min() >= 3 else None\n")
    else:
        s += "classes = None\ny, strat = pd.to_numeric(y_raw, errors=\"raise\").to_numpy(np.float32), None\n"
    s += (f"Xtr, Xte, ytr, yte = train_test_split(X, y, test_size={test!r}, random_state=SEED, stratify=strat)\n"
          f"Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size={val!r} / (1 - {test!r}), random_state=SEED, stratify=ytr if strat is not None else None)\n"
          "prep = TabularPrep().fit(Xtr)  # learned on the training rows only\n")
    if task == "regression":
        s += ("y_mean, y_std = float(ytr.mean()), float(ytr.std() or 1.0)  # targets are standardised for training\n"
              "ytr, yva, yte = ((v - y_mean) / y_std for v in (ytr, yva, yte))\n")
    return s


# ------------------------------------------------------------------ PyTorch

TORCH_CLASSES = {
    "ChannelsFirst": '''
class ChannelsFirst(nn.Module):
    """Runs a channels-first 1D module on a (batch, T, F) sequence."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return self.inner(x.transpose(1, 2)).transpose(1, 2)
''',
    "Residual": '''
class Residual(nn.Module):
    """conv-bn-relu-conv-bn plus the input, then relu."""

    def __init__(self, c, k):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c, c, k, padding="same"), nn.BatchNorm2d(c), nn.ReLU(),
                                  nn.Conv2d(c, c, k, padding="same"), nn.BatchNorm2d(c))
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.body(x) + x)
''',
    "SelfAttention": '''
class SelfAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, x):
        return self.attn(x, x, x, need_weights=False)[0]
''',
    "GlobalPool": '''
class GlobalPool(nn.Module):
    def __init__(self, kind, image):
        super().__init__()
        self.kind, self.image = kind, image

    def forward(self, x):
        dims = (2, 3) if self.image else (1,)
        return x.mean(dim=dims) if self.kind == "avg" else x.amax(dim=dims)
''',
    "Recurrent": '''
class Recurrent(nn.Module):
    """LSTM / GRU / RNN that returns the full sequence or the last step."""

    def __init__(self, kind, in_features, units, return_sequences, bidirectional):
        super().__init__()
        self.rnn = {"lstm": nn.LSTM, "gru": nn.GRU, "simple_rnn": nn.RNN}[kind](in_features, units, batch_first=True, bidirectional=bidirectional)
        self.return_sequences = return_sequences

    def forward(self, x):
        out, _ = self.rnn(x)
        return out if self.return_sequences else out[:, -1, :]
''',
    "Embed": '''
class Embed(nn.Module):
    def __init__(self, vocab, dim):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)

    def forward(self, x):
        return self.emb(x.long())
''',
}

TORCH_ACT = {"relu": "nn.ReLU()", "gelu": "nn.GELU()", "silu": "nn.SiLU()", "leaky_relu": "nn.LeakyReLU()", "elu": "nn.ELU()", "selu": "nn.SELU()",
             "mish": "nn.Mish()", "softplus": "nn.Softplus()", "tanh": "nn.Tanh()", "sigmoid": "nn.Sigmoid()", "softmax": "nn.Softmax(dim=-1)"}


def torch_model(layers: list[dict], input_shape: list[int], n_out: int, shapes: list[list[int]]) -> tuple[list[str], set[str]]:
    lines, used = [], set()
    prev = list(input_shape)
    for layer, shape in zip(layers, shapes, strict=True):
        p, kind = layer.get("params") or {}, layer["type"]

        def pad(k, s, p=p):
            mode = p.get("padding", "same")
            return '"same"' if mode == "same" and s == 1 else str(k // 2 if mode == "same" else 0)

        if kind in ("dense", "output"):
            bias = "" if kind == "output" or p.get("bias", True) else ", bias=False"
            line = f"nn.Linear({prev[-1]}, {'N_OUT' if kind == 'output' else shape[-1]}{bias})"
        elif kind == "activation":
            line = TORCH_ACT[p.get("fn", "relu")]
        elif kind == "dropout":
            line = f"nn.Dropout({float(p.get('rate', 0.2))!r})"
        elif kind == "batchnorm":
            if len(prev) == 3:
                line = f"nn.BatchNorm2d({prev[0]})"
            elif len(prev) == 2:
                used.add("ChannelsFirst")
                line = f"ChannelsFirst(nn.BatchNorm1d({prev[-1]}))"
            else:
                line = f"nn.BatchNorm1d({prev[-1]})"
        elif kind == "layernorm":
            line = f"nn.LayerNorm({prev[-1]})"
        elif kind == "flatten":
            line = "nn.Flatten()"
        elif kind == "conv2d":
            k, s = int(p.get("kernel", 3)), int(p.get("stride", 1))
            line = f"nn.Conv2d({prev[0]}, {shape[0]}, {k}, stride={s}, padding={pad(k, s)})"
        elif kind in ("maxpool2d", "avgpool2d"):
            line = f"nn.{'MaxPool2d' if kind == 'maxpool2d' else 'AvgPool2d'}({int(p.get('pool', 2))})"
        elif kind in ("global_avg_pool", "global_max_pool"):
            used.add("GlobalPool")
            line = f"GlobalPool({_r('avg' if kind == 'global_avg_pool' else 'max')}, image={len(prev) == 3})"
        elif kind == "residual_block":
            used.add("Residual")
            line = f"Residual({prev[0]}, {int(p.get('kernel', 3))})"
        elif kind == "dropout2d":
            line = f"nn.Dropout2d({float(p.get('rate', 0.1))!r})"
        elif kind == "to_sequence":
            line = f"nn.Unflatten(1, ({prev[0]}, 1))"
        elif kind == "conv1d":
            used.add("ChannelsFirst")
            k, s = int(p.get("kernel", 3)), int(p.get("stride", 1))
            line = f"ChannelsFirst(nn.Conv1d({prev[1]}, {shape[1]}, {k}, stride={s}, padding={pad(k, s)}))"
        elif kind in ("maxpool1d", "avgpool1d"):
            used.add("ChannelsFirst")
            line = f"ChannelsFirst(nn.{'MaxPool1d' if kind == 'maxpool1d' else 'AvgPool1d'}({int(p.get('pool', 2))}))"
        elif kind == "attention":
            used.add("SelfAttention")
            line = f"SelfAttention({prev[1]}, {int(p.get('heads', 4))})"
        elif kind == "embedding":
            used.add("Embed")
            line = f"Embed({int(p.get('vocab', 10000))}, {int(p.get('dim', 64))})"
        elif kind in ("lstm", "gru", "simple_rnn"):
            used.add("Recurrent")
            line = (f"Recurrent({_r(kind)}, {prev[-1]}, {int(p.get('units', 64))}, return_sequences={bool(p.get('return_sequences', False))}, "
                    f"bidirectional={bool(p.get('bidirectional', False))})")
        else:
            raise ValueError(f"No code template for layer {kind!r}")
        lines.append(f"    {line},  # -> {tuple(shape)}")
        prev = shape
    return lines, used


def torch_script(cfg: dict, input_shape: list[int], n_outputs: int, dataset_file: str = "data.csv") -> str:
    task = cfg["task"]
    image = len(input_shape) == 3
    t = _training(cfg)
    shapes = _shapes(cfg, input_shape, n_outputs)
    lines, used = torch_model(cfg["layers"], input_shape, n_outputs, shapes)
    img = cfg.get("image") or {}
    augment = {k: v for k, v in (img.get("augment") or {}).items() if v}
    seed = int(cfg.get("seed", 42))
    opt = {"sgd": f"torch.optim.SGD(model.parameters(), lr=LR, momentum={float(t['momentum'])!r}, weight_decay=WD)",
           "rmsprop": "torch.optim.RMSprop(model.parameters(), lr=LR, weight_decay=WD)",
           "adam": "torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)",
           "nadam": "torch.optim.NAdam(model.parameters(), lr=LR, weight_decay=WD)",
           "radam": "torch.optim.RAdam(model.parameters(), lr=LR, weight_decay=WD)",
           "adamax": "torch.optim.Adamax(model.parameters(), lr=LR, weight_decay=WD)",
           "adagrad": "torch.optim.Adagrad(model.parameters(), lr=LR, weight_decay=WD)",
           "adadelta": "torch.optim.Adadelta(model.parameters(), lr=LR, weight_decay=WD)"}.get(t["optimizer"],
                                                                                              "torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)")
    sched = {"step": f"torch.optim.lr_scheduler.StepLR(opt, step_size={int(t['step_size'])}, gamma={float(t['gamma'])!r})",
             "cosine": "torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, EPOCHS))",
             "exponential": f"torch.optim.lr_scheduler.ExponentialLR(opt, gamma={float(t['gamma'])!r})",
             "cosine_restarts": f"torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0={max(1, int(t['step_size']))})",
             "plateau": f"torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor={float(t['gamma'])!r}, patience={max(1, int(t['patience']) // 2)})",
             }.get(t["scheduler"], "None")
    loss_kind = t.get("loss") or ("cross_entropy" if task == "classification" else "mse")
    if task == "classification":
        loss = ("FocalLoss(2.0, class_weights)" if loss_kind == "focal" else
                f"nn.CrossEntropyLoss(weight=class_weights, label_smoothing={float(t.get('label_smoothing') or 0.0)!r})")
    else:
        loss = {"mse": "nn.MSELoss()", "mae": "nn.L1Loss()", "huber": "nn.HuberLoss()"}[loss_kind]

    out = [(f'"""{"Image" if image else "Tabular"} {task} network in PyTorch, generated by Kerniq.\n\n'
           f'Run it with:  python train_pytorch.py path/to/{"images.zip" if image else "data.csv"}\n"""\n\n')]
    out.append("import io\nimport math\nimport random\nimport sys\nimport zipfile\nfrom pathlib import PurePosixPath\n\n"
               "import numpy as np\nimport pandas as pd\nimport torch\nfrom sklearn import metrics as M\nfrom sklearn.model_selection import train_test_split\n"
               "from torch import nn\nfrom torch.utils.data import DataLoader, Dataset, Subset, TensorDataset\n")
    if image:
        out.append("from PIL import Image, ImageEnhance, ImageOps\n")
    out.append(f"\nSEED = {seed}\nDATA = sys.argv[1] if len(sys.argv) > 1 else {_r('images.zip' if image else dataset_file)}\n")
    if not image:
        out.append(f"TARGET = {_r(cfg.get('target'))}\n")
    out.append(f"EPOCHS, BATCH, LR, WD = {int(t['epochs'])}, {int(t['batch_size'])}, {float(t['lr'])!r}, {float(t['weight_decay'])!r}\n"
               f"PATIENCE, GRAD_CLIP = {int(t['patience'])}, {float(t['grad_clip'])!r}\n")
    out.append("\nrandom.seed(SEED)\nnp.random.seed(SEED)\ntorch.manual_seed(SEED)\ndev = torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\")\n")

    out.append("\n# ---------------------------------------------------------------- data\n")
    if image:
        size, ch = int(img.get("size", 64)), int(img.get("channels", 3))
        out.append(LIST_IMAGES)
        out.append(f'''

class ZipImages(Dataset):
    MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    def __init__(self, zip_path, members, labels, augment=None):
        self.zip_path, self.members, self.labels, self.augment, self._zf = zip_path, members, labels, augment or {{}}, None

    def __len__(self):
        return len(self.members)

    def __getitem__(self, i):
        if self._zf is None:
            self._zf = zipfile.ZipFile(self.zip_path)
        img = Image.open(io.BytesIO(self._zf.read(self.members[i]))).convert({_r("L" if ch == 1 else "RGB")}).resize(({size}, {size}))
        if self.augment.get("flip") and torch.rand(1).item() < 0.5:
            img = ImageOps.mirror(img)
        if self.augment.get("vflip") and torch.rand(1).item() < 0.5:
            img = ImageOps.flip(img)
        if self.augment.get("rotate"):
            img = img.rotate(float((torch.rand(1).item() * 2 - 1) * float(self.augment["rotate"])))
        img = jitter_and_crop(img, self.augment, torch.rand(4).tolist())
        a = np.asarray(img, dtype=np.float32) / 255.0
        a = a[None] if a.ndim == 2 else a.transpose(2, 0, 1)
        mean = np.array(self.MEAN if a.shape[0] == 3 else (0.5,), dtype=np.float32)[:, None, None]
        std = np.array(self.STD if a.shape[0] == 3 else (0.5,), dtype=np.float32)[:, None, None]
        return torch.from_numpy((a - mean) / std), torch.tensor(self.labels[i])


classes, members, labels = list_images(DATA)
''')
        out.append(_split_code(task, True, cfg.get("split") or {}))
        out.append(f"aug = ZipImages(DATA, members, labels, {_r(augment)})\nplain = ZipImages(DATA, members, labels)\n"
                   "train_ds, val_ds, test_ds = Subset(aug, tr), Subset(plain, va), Subset(plain, te)\n"
                   "train_labels = np.asarray(labels)[tr]\n")
    else:
        out.append(TABULAR_PREP)
        feats = cfg.get("features") or []
        out.append(TABULAR_LOAD.format(features=f"[c for c in {_r(feats)} if c != TARGET and c in df.columns]" if feats else "[c for c in df.columns if c != TARGET]"))
        out.append(_split_code(task, False, cfg.get("split") or {}))
        out.append("\n\ndef as_dataset(X, y):\n    return TensorDataset(torch.from_numpy(prep.transform(X)), torch.from_numpy(np.asarray(y)))\n\n\n"
                   "train_ds, val_ds, test_ds = as_dataset(Xtr, ytr), as_dataset(Xva, yva), as_dataset(Xte, yte)\ntrain_labels = np.asarray(ytr)\n"
                   f"assert prep.transform(Xtr.head(1)).shape[1] == {input_shape[0]}, \"the data's feature count changed; re-export the code from Kerniq\"\n")

    n_out = "len(classes)" if task == "classification" else "1"
    out.append(f"\n# ---------------------------------------------------------------- model\nN_OUT = {n_out}\n")
    for name in ("ChannelsFirst", "Residual", "SelfAttention", "GlobalPool", "Recurrent", "Embed"):
        if name in used:
            out.append(TORCH_CLASSES[name] + "\n")
    out.append(f"\nmodel = nn.Sequential(  # input {tuple(input_shape)}\n" + "\n".join(lines) + "\n).to(dev)\n")
    if t["init"] not in ("", "default", None):
        fn = {"xavier_uniform": "xavier_uniform_", "xavier_normal": "xavier_normal_", "kaiming_uniform": "kaiming_uniform_",
              "kaiming_normal": "kaiming_normal_", "orthogonal": "orthogonal_"}[t["init"]]
        out.append(f"for m in model.modules():  # weight init: {t['init']}\n    if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)):\n"
                   f"        nn.init.{fn}(m.weight)\n        if m.bias is not None:\n            nn.init.zeros_(m.bias)\n")
    out.append("print(f\"{sum(p.numel() for p in model.parameters()):,} parameters\")\n")

    out.append("\n# ---------------------------------------------------------------- training\n")
    if task == "classification" and loss_kind == "focal":
        out.append('''

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma, self.weight = gamma, weight

    def forward(self, logits, y):
        ce = nn.functional.cross_entropy(logits, y, weight=self.weight, reduction="none")
        pt = torch.exp(-nn.functional.cross_entropy(logits, y, reduction="none"))
        return ((1 - pt) ** self.gamma * ce).mean()


''')
    if task == "classification" and t.get("class_weight") == "balanced":
        out.append("counts = np.bincount(train_labels.astype(int), minlength=N_OUT).astype(np.float32)\n"
                   "class_weights = torch.tensor(len(train_labels) / (N_OUT * np.maximum(counts, 1)), dtype=torch.float32, device=dev)\n")
    elif task == "classification":
        out.append("class_weights = None\n")
    out.append(f"loss_fn = {loss}\nopt = {opt}\nsched = {sched}\n"
               "g = torch.Generator().manual_seed(SEED)\n"
               "train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True, generator=g, drop_last=len(train_ds) > BATCH)\n"
               "val_dl, test_dl = DataLoader(val_ds, batch_size=BATCH * 2), DataLoader(test_ds, batch_size=BATCH * 2)\n")
    squeeze = ".squeeze(-1)" if task == "regression" else ""
    out.append(f'''

def run_epoch(loader, train):
    model.train(train)
    total, n = 0.0, 0
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            loss = loss_fn(model(xb){squeeze}, yb)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if GRAD_CLIP:
                    nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                opt.step()
            if not math.isfinite(loss.item()):
                raise FloatingPointError("Loss became NaN or infinite. Try a lower learning rate or gradient clipping.")
            total, n = total + loss.item() * len(xb), n + len(xb)
    return total / max(n, 1)


best, best_state, stale = math.inf, None, 0
for epoch in range(EPOCHS):
    train_loss, val_loss = run_epoch(train_dl, True), run_epoch(val_dl, False)
    print(f"epoch {{epoch + 1}}: train loss {{train_loss:.4f}}  val loss {{val_loss:.4f}}")
    if sched is not None:
        sched.step(val_loss) if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau) else sched.step()
    if val_loss < best - 1e-6:
        best, stale = val_loss, 0
        best_state = {{k: v.detach().clone() for k, v in model.state_dict().items()}}
    else:
        stale += 1
    if PATIENCE and stale >= PATIENCE:
        print("early stop")
        break
if best_state is not None:
    model.load_state_dict(best_state)  # keep the epoch with the best validation loss
''')
    out.append("\n# ---------------------------------------------------------------- evaluation\n")
    out.append("model.eval()\nfor name, loader in ((\"val\", val_dl), (\"test\", test_dl)):\n    with torch.no_grad():\n"
               "        outs, ys = zip(*[(model(xb.to(dev)).float().cpu(), yb) for xb, yb in loader])\n"
               "    out, y = torch.cat(outs), torch.cat(ys).numpy()\n")
    if task == "classification":
        out.append("    pred = out.argmax(-1).numpy()\n"
                   "    print(f\"{name}: accuracy {M.accuracy_score(y, pred):.4f}  f1 {M.f1_score(y, pred, average='weighted', zero_division=0):.4f}\")\n")
    else:
        out.append("    pred, y = out.squeeze(-1).numpy() * y_std + y_mean, y * y_std + y_mean\n"
                   "    print(f\"{name}: rmse {np.sqrt(M.mean_squared_error(y, pred)):.4f}  mae {M.mean_absolute_error(y, pred):.4f}  r2 {M.r2_score(y, pred):.4f}\")\n")
    out.append("\ntorch.save(model.state_dict(), \"model_state.pt\")\n")
    return "".join(out)


# ------------------------------------------------------------------ Keras

KERAS_INIT = {"default": "glorot_uniform", "xavier_uniform": "glorot_uniform", "xavier_normal": "glorot_normal",
              "kaiming_uniform": "he_uniform", "kaiming_normal": "he_normal", "orthogonal": "orthogonal"}

KERAS_CLASSES = {
    "ResidualBlock": '''
class ResidualBlock(layers.Layer):
    """conv-bn-relu-conv-bn plus the input, then relu."""

    def __init__(self, kernel=3, **kw):
        super().__init__(**kw)
        self.kernel = kernel

    def build(self, input_shape):
        c = input_shape[-1]
        self.c1, self.b1 = layers.Conv2D(c, self.kernel, padding="same"), layers.BatchNormalization()
        self.c2, self.b2 = layers.Conv2D(c, self.kernel, padding="same"), layers.BatchNormalization()
        for layer in (self.c1, self.b1, self.c2, self.b2):
            layer.build(input_shape)

    def call(self, x, training=None):
        h = keras.ops.relu(self.b1(self.c1(x), training=training))
        return keras.ops.relu(self.b2(self.c2(h), training=training) + x)
''',
    "SelfAttention": '''
class SelfAttention(layers.Layer):
    def __init__(self, heads=4, **kw):
        super().__init__(**kw)
        self.heads = heads

    def build(self, input_shape):
        self.mha = layers.MultiHeadAttention(self.heads, key_dim=input_shape[-1] // self.heads)
        self.mha.build(input_shape, input_shape)

    def call(self, x):
        return self.mha(x, x)
''',
}


def keras_model(layers: list[dict], input_shape: list[int], shapes: list[list[int]], init: str) -> tuple[list[str], set[str]]:
    ki = KERAS_INIT.get(init or "default", "glorot_uniform")
    kinit = "" if ki == "glorot_uniform" else f", kernel_initializer={_r(ki)}"
    lines, used = [], set()
    prev = list(input_shape)
    for layer, shape in zip(layers, shapes, strict=True):
        p, kind = layer.get("params") or {}, layer["type"]
        if kind == "dense":
            line = f"layers.Dense({int(p.get('units', 64))}{'' if p.get('bias', True) else ', use_bias=False'}{kinit})"
        elif kind == "output":
            line = f"layers.Dense(N_OUT{kinit})  # logits"
        elif kind == "activation":
            fn = p.get("fn", "relu")
            line = "layers.LeakyReLU()" if fn == "leaky_relu" else f"layers.Activation({_r(fn)})"
        elif kind == "dropout":
            line = f"layers.Dropout({float(p.get('rate', 0.2))!r})"
        elif kind == "batchnorm":
            line = "layers.BatchNormalization()"
        elif kind == "layernorm":
            line = "layers.LayerNormalization()"
        elif kind == "flatten":
            line = "layers.Flatten()"
        elif kind in ("conv2d", "conv1d"):
            cls = "Conv2D" if kind == "conv2d" else "Conv1D"
            line = (f"layers.{cls}({int(p.get('filters', 32))}, {int(p.get('kernel', 3))}, strides={int(p.get('stride', 1))}, "
                    f"padding={_r(p.get('padding', 'same'))}{kinit})")
        elif kind in ("maxpool2d", "avgpool2d", "maxpool1d", "avgpool1d"):
            cls = {"maxpool2d": "MaxPooling2D", "avgpool2d": "AveragePooling2D", "maxpool1d": "MaxPooling1D", "avgpool1d": "AveragePooling1D"}[kind]
            line = f"layers.{cls}({int(p.get('pool', 2))})"
        elif kind in ("global_avg_pool", "global_max_pool"):
            line = f"layers.Global{'Average' if kind == 'global_avg_pool' else 'Max'}Pooling{'2D' if len(prev) == 3 else '1D'}()"
        elif kind == "residual_block":
            used.add("ResidualBlock")
            line = f"ResidualBlock({int(p.get('kernel', 3))})"
        elif kind == "dropout2d":
            line = f"layers.SpatialDropout2D({float(p.get('rate', 0.1))!r})"
        elif kind == "to_sequence":
            line = f"layers.Reshape(({prev[0]}, 1))"
        elif kind == "attention":
            used.add("SelfAttention")
            line = f"SelfAttention({int(p.get('heads', 4))})"
        elif kind == "embedding":
            line = f"layers.Embedding({int(p.get('vocab', 10000))}, {int(p.get('dim', 64))})"
        elif kind in ("lstm", "gru", "simple_rnn"):
            cls = {"lstm": "LSTM", "gru": "GRU", "simple_rnn": "SimpleRNN"}[kind]
            rnn = f"layers.{cls}({int(p.get('units', 64))}, return_sequences={bool(p.get('return_sequences', False))})"
            line = f"layers.Bidirectional({rnn})" if p.get("bidirectional") else rnn
        else:
            raise ValueError(f"No code template for layer {kind!r}")
        shown = (shape[1], shape[2], shape[0]) if len(shape) == 3 else tuple(shape)
        lines.append(f"    {line},  # -> {shown}")
        prev = shape
    return lines, used


def keras_script(cfg: dict, input_shape: list[int], n_outputs: int, dataset_file: str = "data.csv") -> str:
    task = cfg["task"]
    image = len(input_shape) == 3
    t = _training(cfg)
    shapes = _shapes(cfg, input_shape, n_outputs)
    lines, used = keras_model(cfg["layers"], input_shape, shapes, t["init"])
    img = cfg.get("image") or {}
    augment = {k: v for k, v in (img.get("augment") or {}).items() if v}
    seed = int(cfg.get("seed", 42))
    lr = "LR"
    if t["scheduler"] == "cosine":
        lr = "keras.optimizers.schedules.CosineDecay(LR, decay_steps=max(1, EPOCHS * steps))"
    elif t["scheduler"] == "cosine_restarts":
        lr = f"keras.optimizers.schedules.CosineDecayRestarts(LR, first_decay_steps=max(1, {int(t['step_size'])} * steps))"
    elif t["scheduler"] == "exponential":
        lr = f"keras.optimizers.schedules.ExponentialDecay(LR, decay_steps=max(1, steps), decay_rate={float(t['gamma'])!r})"
    clip = f", clipnorm={float(t['grad_clip'])!r}" if float(t["grad_clip"]) else ""
    wd = float(t["weight_decay"]) or None
    if t["optimizer"] == "sgd":
        opt = f"keras.optimizers.SGD({lr}, momentum={float(t['momentum'])!r}, weight_decay={wd!r}{clip})"
    elif t["optimizer"] in ("rmsprop", "adam", "nadam", "adamax", "adagrad", "adadelta"):
        cls = {"rmsprop": "RMSprop", "adam": "Adam", "nadam": "Nadam", "adamax": "Adamax", "adagrad": "Adagrad", "adadelta": "Adadelta"}[t["optimizer"]]
        opt = f"keras.optimizers.{cls}({lr}, weight_decay={wd!r}{clip})"
    else:
        opt = f"keras.optimizers.AdamW({lr}, weight_decay={float(t['weight_decay']) or 0.004!r}{clip})"
    loss_kind = t.get("loss") or ("cross_entropy" if task == "classification" else "mse")
    loss = {"cross_entropy": "keras.losses.SparseCategoricalCrossentropy(from_logits=True)", "focal": "sparse_focal",
            "mse": "keras.losses.MeanSquaredError()", "mae": "keras.losses.MeanAbsoluteError()", "huber": "keras.losses.Huber()"}[loss_kind]

    out = [(f'"""{"Image" if image else "Tabular"} {task} network in Keras, generated by Kerniq.\n\n'
           f'Run it with:  python train_keras.py path/to/{"images.zip" if image else "data.csv"}\n"""\n\n')]
    out.append("import io\nimport math\nimport os\nimport sys\nimport zipfile\nfrom pathlib import PurePosixPath\n\n"
               "os.environ.setdefault(\"TF_CPP_MIN_LOG_LEVEL\", \"2\")\n\n"
               "import keras  # noqa: E402\nimport numpy as np  # noqa: E402\nimport pandas as pd  # noqa: E402\nfrom keras import layers  # noqa: E402\n"
               "from sklearn import metrics as M  # noqa: E402\nfrom sklearn.model_selection import train_test_split  # noqa: E402\n")
    if image:
        out.append("from PIL import Image, ImageEnhance, ImageOps  # noqa: E402\n")
    out.append(f"\nSEED = {seed}\nDATA = sys.argv[1] if len(sys.argv) > 1 else {_r('images.zip' if image else dataset_file)}\n")
    if not image:
        out.append(f"TARGET = {_r(cfg.get('target'))}\n")
    out.append(f"EPOCHS, BATCH, LR, PATIENCE = {int(t['epochs'])}, {int(t['batch_size'])}, {float(t['lr'])!r}, {int(t['patience'])}\n"
               "keras.utils.set_random_seed(SEED)\n")
    out.append("\n# ---------------------------------------------------------------- data\n")
    if image:
        size, ch = int(img.get("size", 64)), int(img.get("channels", 3))
        out.append(LIST_IMAGES)
        out.append(f'''

class ZipBatches(keras.utils.PyDataset):
    def __init__(self, members, labels, shuffle=False, augment=None, **kw):
        super().__init__(**kw)
        self.members, self.labels, self.shuffle, self.augment = list(members), np.asarray(labels), shuffle, augment or {{}}
        self.rng, self.order, self._zf = np.random.default_rng(SEED), np.arange(len(self.members)), None
        if shuffle:
            self.rng.shuffle(self.order)

    def __len__(self):
        return math.ceil(len(self.members) / BATCH)

    def load(self, name):
        if self._zf is None:
            self._zf = zipfile.ZipFile(DATA)
        img = Image.open(io.BytesIO(self._zf.read(name))).convert({_r("L" if ch == 1 else "RGB")}).resize(({size}, {size}))
        if self.augment.get("flip") and self.rng.random() < 0.5:
            img = ImageOps.mirror(img)
        if self.augment.get("vflip") and self.rng.random() < 0.5:
            img = ImageOps.flip(img)
        if self.augment.get("rotate"):
            img = img.rotate(float((self.rng.random() * 2 - 1) * float(self.augment["rotate"])))
        if self.augment:
            img = jitter_and_crop(img, self.augment, self.rng.random(4).tolist())
        a = np.asarray(img, dtype=np.float32) / 255.0
        return ((a[..., None] if a.ndim == 2 else a) - 0.5) / 0.5

    def __getitem__(self, i):
        idx = self.order[i * BATCH:(i + 1) * BATCH]
        return np.stack([self.load(self.members[j]) for j in idx]), self.labels[idx]

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)


classes, members, labels = list_images(DATA)
''')
        out.append(_split_code(task, True, cfg.get("split") or {}))
        out.append("subset = lambda ix: ([members[i] for i in ix], [labels[i] for i in ix])  # noqa: E731\n"
                   f"train_data = ZipBatches(*subset(tr), shuffle=True, augment={_r(augment)})\n"
                   "val_data, test_data = ZipBatches(*subset(va)), ZipBatches(*subset(te))\ntrain_labels = np.asarray(labels)[tr]\n"
                   "steps = len(train_data)\nfit_data = {\"x\": train_data, \"validation_data\": val_data}\n")
    else:
        out.append(TABULAR_PREP)
        feats = cfg.get("features") or []
        out.append(TABULAR_LOAD.format(features=f"[c for c in {_r(feats)} if c != TARGET and c in df.columns]" if feats else "[c for c in df.columns if c != TARGET]"))
        out.append(_split_code(task, False, cfg.get("split") or {}))
        out.append("train_data, val_data, test_data = (prep.transform(Xtr), ytr), (prep.transform(Xva), yva), (prep.transform(Xte), yte)\n"
                   f"assert train_data[0].shape[1] == {input_shape[0]}, \"the data's feature count changed; re-export the code from Kerniq\"\n"
                   "train_labels = np.asarray(ytr)\nsteps = math.ceil(len(ytr) / BATCH)\n"
                   "fit_data = {\"x\": train_data[0], \"y\": train_data[1], \"batch_size\": BATCH, \"validation_data\": val_data, \"shuffle\": True}\n")
    out.append("\n# ---------------------------------------------------------------- model\n")
    for name in ("ResidualBlock", "SelfAttention"):
        if name in used:
            out.append(KERAS_CLASSES[name] + "\n")
    shown = (input_shape[1], input_shape[2], input_shape[0]) if image else tuple(input_shape)
    out.append(f"\nN_OUT = {'len(classes)' if task == 'classification' else 1}\nmodel = keras.Sequential([\n    keras.Input(shape={shown}),\n" + "\n".join(lines) + "\n])\n")
    if loss_kind == "focal":
        out.append("\n\ndef sparse_focal(y_true, logits, gamma=2.0):\n"
                   "    ce = keras.losses.sparse_categorical_crossentropy(y_true, logits, from_logits=True)\n"
                   "    return keras.ops.power(1.0 - keras.ops.exp(-ce), gamma) * ce\n\n\n")
    out.append(f"model.compile(optimizer={opt}, loss={loss}, metrics={_r(['accuracy'] if task == 'classification' else [])})\nmodel.summary()\n")
    out.append("\n# ---------------------------------------------------------------- training\n")
    out.append("callbacks = []\nif PATIENCE:\n    callbacks.append(keras.callbacks.EarlyStopping(patience=PATIENCE, restore_best_weights=True))\n")
    if t["scheduler"] == "step":
        out.append(f"callbacks.append(keras.callbacks.LearningRateScheduler(lambda e, lr: LR * {float(t['gamma'])!r} ** (e // {int(t['step_size'])})))\n")
    elif t["scheduler"] == "plateau":
        out.append(f"callbacks.append(keras.callbacks.ReduceLROnPlateau(factor={float(t['gamma'])!r}, patience={max(1, int(t['patience']) // 2)}))\n")
    if task == "classification" and t.get("class_weight") == "balanced":
        out.append("counts = np.bincount(train_labels.astype(int), minlength=N_OUT)\n"
                   "fit_data[\"class_weight\"] = {i: float(len(train_labels) / (N_OUT * max(c, 1))) for i, c in enumerate(counts)}\n")
    out.append("model.fit(epochs=EPOCHS, callbacks=callbacks, verbose=2, **fit_data)\n")
    out.append("\n# ---------------------------------------------------------------- evaluation\n")
    out.append('''

def predict(data):
    if isinstance(data, tuple):
        return model.predict(data[0], verbose=0), data[1]
    outs, ys = zip(*[(model.predict_on_batch(data[i][0]), data[i][1]) for i in range(len(data))])
    return np.concatenate(outs), np.concatenate(ys)


for name, data in (("val", val_data), ("test", test_data)):
    out, y = predict(data)
''')
    if task == "classification":
        out.append("    pred = np.asarray(out).argmax(1)\n"
                   "    print(f\"{name}: accuracy {M.accuracy_score(y, pred):.4f}  f1 {M.f1_score(y, pred, average='weighted', zero_division=0):.4f}\")\n")
    else:
        out.append("    pred, y = np.asarray(out).squeeze(-1) * y_std + y_mean, np.asarray(y) * y_std + y_mean\n"
                   "    print(f\"{name}: rmse {np.sqrt(M.mean_squared_error(y, pred)):.4f}  mae {M.mean_absolute_error(y, pred):.4f}  r2 {M.r2_score(y, pred):.4f}\")\n")
    out.append("\nmodel.save(\"model.keras\")\n")
    return "".join(out)
