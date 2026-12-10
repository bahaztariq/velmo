"""Turn a visual-builder spec into a torch.nn.Sequential with the same shapes netspec predicts."""

from __future__ import annotations

from torch import nn

from kerniq_api.netspec import infer

ACT = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "leaky_relu": nn.LeakyReLU, "elu": nn.ELU,
       "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "softmax": lambda: nn.Softmax(dim=-1)}


class Recurrent(nn.Module):
    """LSTM/GRU that returns either the full sequence or the last step, batch first."""

    def __init__(self, kind: str, in_features: int, units: int, return_sequences: bool, bidirectional: bool):
        super().__init__()
        cls = nn.LSTM if kind == "lstm" else nn.GRU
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
            mods.append(nn.BatchNorm2d(prev[0]) if len(prev) == 3 else nn.BatchNorm1d(prev[-1]))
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
        elif kind == "global_avg_pool":
            mods.append(nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten()))
        elif kind == "embedding":
            mods.append(Embed(int(p.get("vocab", 10000)), int(p.get("dim", 64))))
        elif kind in ("lstm", "gru"):
            mods.append(Recurrent(kind, prev[-1], int(p.get("units", 64)), bool(p.get("return_sequences", False)),
                                  bool(p.get("bidirectional", False))))
        prev = info["shape"]
    return nn.Sequential(*mods)
