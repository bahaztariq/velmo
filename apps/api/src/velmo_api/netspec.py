"""Neural network specs for the visual builder: layer catalog, shape inference and parameter counts.

A spec is a list of layers applied in order to an input shape (batch dimension left out).
Images are channels-first (C, H, W), as in PyTorch; the Keras engine converts to
channels-last itself. Pure Python, so the API can validate a network without ML libraries.
"""

from __future__ import annotations

import math


def P(name, kind, default, **extra):
    return {"name": name, "type": kind, "default": default, **extra}


ACTIVATIONS = ["relu", "gelu", "silu", "leaky_relu", "elu", "selu", "mish", "softplus", "tanh", "sigmoid", "softmax"]
INITS = ["default", "xavier_uniform", "xavier_normal", "kaiming_uniform", "kaiming_normal", "orthogonal"]

LAYERS: dict[str, dict] = {
    "dense": {"label": "Dense", "group": "Core", "params": [P("units", "int", 64, min=1, max=65536), P("bias", "bool", True)]},
    "activation": {"label": "Activation", "group": "Core", "params": [P("fn", "choice", "relu", choices=ACTIVATIONS)]},
    "dropout": {"label": "Dropout", "group": "Regularization", "params": [P("rate", "float", 0.2, min=0.0, max=0.95)]},
    "batchnorm": {"label": "Batch norm", "group": "Regularization", "params": []},
    "layernorm": {"label": "Layer norm", "group": "Regularization", "params": []},
    "flatten": {"label": "Flatten", "group": "Core", "params": []},
    "conv2d": {"label": "Conv 2D", "group": "Convolution", "params": [
        P("filters", "int", 32, min=1, max=4096), P("kernel", "int", 3, min=1, max=15), P("stride", "int", 1, min=1, max=8),
        P("padding", "choice", "same", choices=["same", "valid"])]},
    "maxpool2d": {"label": "Max pool 2D", "group": "Convolution", "params": [P("pool", "int", 2, min=1, max=8)]},
    "avgpool2d": {"label": "Average pool 2D", "group": "Convolution", "params": [P("pool", "int", 2, min=1, max=8)]},
    "global_avg_pool": {"label": "Global average pool", "group": "Convolution", "params": []},
    "global_max_pool": {"label": "Global max pool", "group": "Convolution", "params": []},
    "residual_block": {"label": "Residual block", "group": "Convolution", "params": [P("kernel", "int", 3, min=1, max=7)]},
    "dropout2d": {"label": "Spatial dropout", "group": "Regularization", "params": [P("rate", "float", 0.1, min=0.0, max=0.9)]},
    "to_sequence": {"label": "Reshape to sequence", "group": "Sequence", "params": []},
    "conv1d": {"label": "Conv 1D", "group": "Sequence", "params": [
        P("filters", "int", 32, min=1, max=4096), P("kernel", "int", 3, min=1, max=31), P("stride", "int", 1, min=1, max=8),
        P("padding", "choice", "same", choices=["same", "valid"])]},
    "maxpool1d": {"label": "Max pool 1D", "group": "Sequence", "params": [P("pool", "int", 2, min=1, max=16)]},
    "avgpool1d": {"label": "Average pool 1D", "group": "Sequence", "params": [P("pool", "int", 2, min=1, max=16)]},
    "simple_rnn": {"label": "Simple RNN", "group": "Sequence", "params": [P("units", "int", 64, min=1, max=4096), P("return_sequences", "bool", False), P("bidirectional", "bool", False)]},
    "attention": {"label": "Self-attention", "group": "Sequence", "params": [P("heads", "int", 4, min=1, max=64)]},
    "embedding": {"label": "Embedding", "group": "Sequence", "params": [P("vocab", "int", 10000, min=2, max=1_000_000), P("dim", "int", 64, min=1, max=4096)]},
    "lstm": {"label": "LSTM", "group": "Sequence", "params": [P("units", "int", 64, min=1, max=4096), P("return_sequences", "bool", False), P("bidirectional", "bool", False)]},
    "gru": {"label": "GRU", "group": "Sequence", "params": [P("units", "int", 64, min=1, max=4096), P("return_sequences", "bool", False), P("bidirectional", "bool", False)]},
    "output": {"label": "Output head", "group": "Core", "params": []},
}

# Ready-made networks. "output" is sized at train time from the task (classes or 1).
TEMPLATES: dict[str, dict] = {
    "mlp": {"label": "MLP for tables", "input": "tabular", "layers": [
        {"type": "dense", "params": {"units": 128}}, {"type": "activation", "params": {"fn": "relu"}}, {"type": "dropout", "params": {"rate": 0.2}},
        {"type": "dense", "params": {"units": 64}}, {"type": "activation", "params": {"fn": "relu"}}, {"type": "output", "params": {}}]},
    "small_cnn": {"label": "Small CNN for images", "input": "image", "layers": [
        {"type": "conv2d", "params": {"filters": 32}}, {"type": "batchnorm", "params": {}}, {"type": "activation", "params": {"fn": "relu"}}, {"type": "maxpool2d", "params": {"pool": 2}},
        {"type": "conv2d", "params": {"filters": 64}}, {"type": "batchnorm", "params": {}}, {"type": "activation", "params": {"fn": "relu"}}, {"type": "maxpool2d", "params": {"pool": 2}},
        {"type": "conv2d", "params": {"filters": 128}}, {"type": "activation", "params": {"fn": "relu"}}, {"type": "global_avg_pool", "params": {}},
        {"type": "dropout", "params": {"rate": 0.3}}, {"type": "output", "params": {}}]},
    "lenet": {"label": "LeNet-5", "input": "image", "layers": [
        {"type": "conv2d", "params": {"filters": 6, "kernel": 5, "padding": "valid"}}, {"type": "activation", "params": {"fn": "tanh"}}, {"type": "avgpool2d", "params": {"pool": 2}},
        {"type": "conv2d", "params": {"filters": 16, "kernel": 5, "padding": "valid"}}, {"type": "activation", "params": {"fn": "tanh"}}, {"type": "avgpool2d", "params": {"pool": 2}},
        {"type": "flatten", "params": {}}, {"type": "dense", "params": {"units": 120}}, {"type": "activation", "params": {"fn": "tanh"}},
        {"type": "dense", "params": {"units": 84}}, {"type": "activation", "params": {"fn": "tanh"}}, {"type": "output", "params": {}}]},
    "vgg_tiny": {"label": "VGG-style (3 blocks)", "input": "image", "layers": [
        *[layer for f in (32, 64, 128) for layer in (
            {"type": "conv2d", "params": {"filters": f}}, {"type": "activation", "params": {"fn": "relu"}},
            {"type": "conv2d", "params": {"filters": f}}, {"type": "activation", "params": {"fn": "relu"}}, {"type": "maxpool2d", "params": {"pool": 2}})],
        {"type": "flatten", "params": {}}, {"type": "dense", "params": {"units": 256}}, {"type": "activation", "params": {"fn": "relu"}},
        {"type": "dropout", "params": {"rate": 0.5}}, {"type": "output", "params": {}}]},
}


class SpecError(ValueError):
    def __init__(self, index: int, message: str):
        super().__init__(f"Layer {index + 1}: {message}")
        self.index = index
        self.message = message


def _param(layer: dict, name: str):
    p = layer.get("params") or {}
    spec = next(x for x in LAYERS[layer["type"]]["params"] if x["name"] == name)
    v = p.get(name, spec["default"])
    if spec["type"] == "int":
        v = int(v)
        if v < spec.get("min", -math.inf) or v > spec.get("max", math.inf):
            raise ValueError(f"{name} must be between {spec['min']} and {spec['max']}")
    elif spec["type"] == "float":
        v = float(v)
        if v < spec.get("min", -math.inf) or v > spec.get("max", math.inf):
            raise ValueError(f"{name} must be between {spec['min']} and {spec['max']}")
    elif spec["type"] == "bool":
        v = bool(v)
    elif spec["type"] == "choice" and v not in spec["choices"]:
        raise ValueError(f"{name} must be one of {', '.join(spec['choices'])}")
    return v


def _conv_out(size: int, k: int, s: int, padding: str) -> int:
    return math.ceil(size / s) if padding == "same" else (size - k) // s + 1


def infer(layers: list[dict], input_shape: list[int], n_outputs: int) -> dict:
    """Walk the spec. Returns per-layer output shapes and parameter counts, or raises SpecError."""
    shape = [int(x) for x in input_shape]
    if not shape or any(x <= 0 for x in shape):
        raise SpecError(-1, "input shape must be positive")
    out, total = [], 0
    if not layers:
        raise SpecError(0, "add at least one layer")
    for i, layer in enumerate(layers):
        kind = layer.get("type")
        if kind not in LAYERS:
            raise SpecError(i, f"unknown layer type {kind!r}")
        try:
            params = 0
            if kind in ("dense", "output"):
                units = n_outputs if kind == "output" else _param(layer, "units")
                bias = True if kind == "output" else _param(layer, "bias")
                if len(shape) != 1 and kind == "output":
                    raise ValueError(f"needs a flat input, got {tuple(shape)}. Add Flatten or Global average pool first")
                params = shape[-1] * units + (units if bias else 0)
                shape = [*shape[:-1], units]
            elif kind in ("activation", "dropout"):
                _param(layer, "fn" if kind == "activation" else "rate")
            elif kind == "batchnorm":
                params = 2 * (shape[0] if len(shape) == 3 else shape[-1])
            elif kind == "layernorm":
                params = 2 * shape[-1]
            elif kind == "flatten":
                shape = [math.prod(shape)]
            elif kind == "conv2d":
                if len(shape) != 3:
                    raise ValueError(f"needs an image-shaped input (C, H, W), got {tuple(shape)}")
                f, k, s, pad = (_param(layer, n) for n in ("filters", "kernel", "stride", "padding"))
                c, h, w = shape
                if pad == "valid" and (h < k or w < k):
                    raise ValueError(f"kernel {k} is larger than the {h}×{w} input")
                params = c * f * k * k + f
                shape = [f, _conv_out(h, k, s, pad), _conv_out(w, k, s, pad)]
            elif kind in ("maxpool2d", "avgpool2d"):
                if len(shape) != 3:
                    raise ValueError(f"needs an image-shaped input (C, H, W), got {tuple(shape)}")
                p = _param(layer, "pool")
                if shape[1] < p or shape[2] < p:
                    raise ValueError(f"pool {p} is larger than the {shape[1]}×{shape[2]} input")
                shape = [shape[0], shape[1] // p, shape[2] // p]
            elif kind in ("global_avg_pool", "global_max_pool"):
                if len(shape) == 3:
                    shape = [shape[0]]
                elif len(shape) == 2:
                    shape = [shape[1]]  # a sequence (T, F) pools over time
                else:
                    raise ValueError(f"needs an image (C, H, W) or a sequence (T, F), got {tuple(shape)}")
            elif kind in ("residual_block", "dropout2d"):
                if len(shape) != 3:
                    raise ValueError(f"needs an image-shaped input (C, H, W), got {tuple(shape)}")
                if kind == "residual_block":
                    c, k = shape[0], _param(layer, "kernel")
                    params = 2 * (c * c * k * k + c) + 2 * 2 * c  # two convs and two batch norms; shape unchanged
                else:
                    _param(layer, "rate")
            elif kind == "to_sequence":
                if len(shape) != 1:
                    raise ValueError(f"turns a flat input into (T, 1), got {tuple(shape)}")
                shape = [shape[0], 1]
            elif kind == "conv1d":
                if len(shape) != 2:
                    raise ValueError(f"needs a sequence (T, F), got {tuple(shape)}. Add Reshape to sequence or Embedding first")
                f, k, st, pad = (_param(layer, n) for n in ("filters", "kernel", "stride", "padding"))
                if pad == "valid" and shape[0] < k:
                    raise ValueError(f"kernel {k} is longer than the sequence ({shape[0]})")
                params = shape[1] * f * k + f
                shape = [_conv_out(shape[0], k, st, pad), f]
            elif kind in ("maxpool1d", "avgpool1d"):
                if len(shape) != 2:
                    raise ValueError(f"needs a sequence (T, F), got {tuple(shape)}")
                pool = _param(layer, "pool")
                if shape[0] < pool:
                    raise ValueError(f"pool {pool} is longer than the sequence ({shape[0]})")
                shape = [shape[0] // pool, shape[1]]
            elif kind == "attention":
                if len(shape) != 2:
                    raise ValueError(f"needs a sequence (T, F), got {tuple(shape)}")
                heads, f = _param(layer, "heads"), shape[1]
                if f % heads:
                    raise ValueError(f"{f} features can't be split evenly into {heads} heads")
                params = 4 * f * f + 4 * f
            elif kind == "embedding":
                if len(shape) != 1:
                    raise ValueError(f"needs a sequence of token ids (T,), got {tuple(shape)}")
                vocab, dim = _param(layer, "vocab"), _param(layer, "dim")
                params = vocab * dim
                shape = [shape[0], dim]
            elif kind in ("lstm", "gru", "simple_rnn"):
                if len(shape) != 2:
                    raise ValueError(f"needs a sequence (T, features), got {tuple(shape)}")
                units, seq, bi = _param(layer, "units"), _param(layer, "return_sequences"), _param(layer, "bidirectional")
                gates = {"lstm": 4, "gru": 3, "simple_rnn": 1}[kind]
                d = 2 if bi else 1
                params = d * gates * (shape[1] * units + units * units + 2 * units)  # PyTorch counts two bias vectors
                shape = [shape[0], units * d] if seq else [units * d]
            if any(x <= 0 for x in shape):
                raise ValueError(f"shrinks the input to {tuple(shape)}. Use fewer pooling layers or a larger input")
        except SpecError:
            raise
        except (ValueError, TypeError) as exc:
            raise SpecError(i, str(exc)) from None
        total += params
        out.append({"type": kind, "shape": shape, "params": params})
    if layers[-1]["type"] != "output":
        raise SpecError(len(layers) - 1, "the last layer must be the Output head")
    return {"layers": out, "total_params": total, "output_shape": shape}
