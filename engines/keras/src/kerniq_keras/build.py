"""Turn a visual-builder spec into a keras.Sequential. Images are channels-last here."""

from __future__ import annotations

import keras
from keras import layers as L

from kerniq_api.netspec import infer


def keras_input_shape(input_shape: list[int]) -> tuple[int, ...]:
    return (input_shape[1], input_shape[2], input_shape[0]) if len(input_shape) == 3 else tuple(input_shape)


def build(layers: list[dict], input_shape: list[int], n_outputs: int, task: str) -> keras.Sequential:
    infer(layers, input_shape, n_outputs)  # same validation and error messages as the builder
    mods: list = [keras.Input(shape=keras_input_shape(input_shape))]
    for layer in layers:
        p = layer.get("params") or {}
        kind = layer["type"]
        if kind == "dense":
            mods.append(L.Dense(int(p.get("units", 64)), use_bias=bool(p.get("bias", True))))
        elif kind == "output":
            mods.append(L.Dense(n_outputs))  # logits; the loss applies softmax
        elif kind == "activation":
            fn = p.get("fn", "relu")
            mods.append(L.LeakyReLU() if fn == "leaky_relu" else L.Activation(fn))
        elif kind == "dropout":
            mods.append(L.Dropout(float(p.get("rate", 0.2))))
        elif kind == "batchnorm":
            mods.append(L.BatchNormalization())
        elif kind == "layernorm":
            mods.append(L.LayerNormalization())
        elif kind == "flatten":
            mods.append(L.Flatten())
        elif kind == "conv2d":
            mods.append(L.Conv2D(int(p.get("filters", 32)), int(p.get("kernel", 3)), strides=int(p.get("stride", 1)), padding=p.get("padding", "same")))
        elif kind == "maxpool2d":
            mods.append(L.MaxPooling2D(int(p.get("pool", 2))))
        elif kind == "avgpool2d":
            mods.append(L.AveragePooling2D(int(p.get("pool", 2))))
        elif kind == "global_avg_pool":
            mods.append(L.GlobalAveragePooling2D())
        elif kind == "embedding":
            mods.append(L.Embedding(int(p.get("vocab", 10000)), int(p.get("dim", 64))))
        elif kind in ("lstm", "gru"):
            cls = L.LSTM if kind == "lstm" else L.GRU
            rnn = cls(int(p.get("units", 64)), return_sequences=bool(p.get("return_sequences", False)))
            mods.append(L.Bidirectional(rnn) if p.get("bidirectional") else rnn)
    return keras.Sequential(mods)
