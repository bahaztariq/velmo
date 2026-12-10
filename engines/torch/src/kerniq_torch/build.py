"""Turn a visual-builder spec into a torch.nn.Sequential with the same shapes netspec predicts."""

from __future__ import annotations

from torch import nn

from kerniq_api.netspec import infer

ACT = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "leaky_relu": nn.LeakyReLU, "elu": nn.ELU, "selu": nn.SELU,
       "mish": nn.Mish, "softplus": nn.Softplus, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "softmax": lambda: nn.Softmax(dim=-1)}


class ChannelsFirst(nn.Module):
    """Runs a channels-first 1D module (Conv1d, pools, BatchNorm1d) on a (batch, T, F) sequence."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return self.inner(x.transpose(1, 2)).transpose(1, 2)


class Residual(nn.Module):
    """conv-bn-relu-conv-bn plus the input, then relu (same channels and size)."""

    def __init__(self, c: int, k: int):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c, c, k, padding="same"), nn.BatchNorm2d(c), nn.ReLU(),
                                  nn.Conv2d(c, c, k, padding="same"), nn.BatchNorm2d(c))
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.body(x) + x)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, x):
        return self.attn(x, x, x, need_weights=False)[0]


class GlobalPool(nn.Module):
    def __init__(self, kind: str, image: bool):
        super().__init__()
        self.kind, self.image = kind, image

    def forward(self, x):
        dims = (2, 3) if self.image else (1,)
        return x.mean(dim=dims) if self.kind == "avg" else x.amax(dim=dims)


def init_weights(model: nn.Module, scheme: str) -> None:
    """Weight initialisation for Linear and Conv layers; "default" keeps PyTorch's own."""
    if scheme in (None, "", "default"):
        return
    fn = {"xavier_uniform": nn.init.xavier_uniform_, "xavier_normal": nn.init.xavier_normal_,
          "kaiming_uniform": nn.init.kaiming_uniform_, "kaiming_normal": nn.init.kaiming_normal_, "orthogonal": nn.init.orthogonal_}[scheme]
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            fn(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class Recurrent(nn.Module):
    """LSTM/GRU that returns either the full sequence or the last step, batch first."""

    def __init__(self, kind: str, in_features: int, units: int, return_sequences: bool, bidirectional: bool):
        super().__init__()
        cls = {"lstm": nn.LSTM, "gru": nn.GRU, "simple_rnn": nn.RNN}[kind]
        self.rnn = cls(in_features, units, batch_first=True, bidirectional=bidirectional)
        self.return_sequences = return_sequences

    def forward(self, x):
        out, _ = self.rnn(x)
        return out if self.return_sequences else out[:, -1, :]


class Embed(nn.Module):
    def __init__(self, vocab: int, dim: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)

    def forward(self, x):
        return self.emb(x.long())


def build(layers: list[dict], input_shape: list[int], n_outputs: int) -> nn.Sequential:
    shapes = infer(layers, input_shape, n_outputs)["layers"]
    mods: list[nn.Module] = []
    prev = list(input_shape)
    for layer, info in zip(layers, shapes, strict=True):
        p = layer.get("params") or {}
        kind = layer["type"]
        if kind in ("dense", "output"):
            mods.append(nn.Linear(prev[-1], info["shape"][-1], bias=p.get("bias", True) if kind == "dense" else True))
        elif kind == "activation":
            mods.append(ACT[p.get("fn", "relu")]())
        elif kind == "dropout":
            mods.append(nn.Dropout(float(p.get("rate", 0.2))))
        elif kind == "batchnorm":
            if len(prev) == 3:
                mods.append(nn.BatchNorm2d(prev[0]))
            elif len(prev) == 2:
                mods.append(ChannelsFirst(nn.BatchNorm1d(prev[-1])))
            else:
                mods.append(nn.BatchNorm1d(prev[-1]))
        elif kind == "layernorm":
            mods.append(nn.LayerNorm(prev[-1]))
        elif kind == "flatten":
            mods.append(nn.Flatten())
        elif kind == "conv2d":
            k, s = int(p.get("kernel", 3)), int(p.get("stride", 1))
            pad = p.get("padding", "same")
            # PyTorch's padding="same" only allows stride 1; compute explicit padding otherwise.
            padding = "same" if pad == "same" and s == 1 else (k // 2 if pad == "same" else 0)
            mods.append(nn.Conv2d(prev[0], info["shape"][0], k, stride=s, padding=padding))
        elif kind == "maxpool2d":
            mods.append(nn.MaxPool2d(int(p.get("pool", 2))))
        elif kind == "avgpool2d":
            mods.append(nn.AvgPool2d(int(p.get("pool", 2))))
        elif kind in ("global_avg_pool", "global_max_pool"):
            mods.append(GlobalPool("avg" if kind == "global_avg_pool" else "max", image=len(prev) == 3))
        elif kind == "residual_block":
            mods.append(Residual(prev[0], int(p.get("kernel", 3))))
        elif kind == "dropout2d":
            mods.append(nn.Dropout2d(float(p.get("rate", 0.1))))
        elif kind == "to_sequence":
            mods.append(nn.Unflatten(1, (prev[0], 1)))
        elif kind == "conv1d":
            k, s = int(p.get("kernel", 3)), int(p.get("stride", 1))
            pad = p.get("padding", "same")
            padding = "same" if pad == "same" and s == 1 else (k // 2 if pad == "same" else 0)
            mods.append(ChannelsFirst(nn.Conv1d(prev[1], info["shape"][1], k, stride=s, padding=padding)))
        elif kind in ("maxpool1d", "avgpool1d"):
            pool = int(p.get("pool", 2))
            mods.append(ChannelsFirst(nn.MaxPool1d(pool) if kind == "maxpool1d" else nn.AvgPool1d(pool)))
        elif kind == "attention":
            mods.append(SelfAttention(prev[1], int(p.get("heads", 4))))
        elif kind == "embedding":
            mods.append(Embed(int(p.get("vocab", 10000)), int(p.get("dim", 64))))
        elif kind in ("lstm", "gru", "simple_rnn"):
            mods.append(Recurrent(kind, prev[-1], int(p.get("units", 64)), bool(p.get("return_sequences", False)),
                                  bool(p.get("bidirectional", False))))
        prev = info["shape"]
    return nn.Sequential(*mods)
