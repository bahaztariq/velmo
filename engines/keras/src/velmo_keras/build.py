"""Turn a visual-builder spec into a keras.Sequential. Images are channels-last here."""

from __future__ import annotations

import keras
from keras import layers as L

from velmo_api.netspec import infer

INITS = {"default": "glorot_uniform", "xavier_uniform": "glorot_uniform", "xavier_normal": "glorot_normal",
         "kaiming_uniform": "he_uniform", "kaiming_normal": "he_normal", "orthogonal": "orthogonal"}


@keras.saving.register_keras_serializable(package="kerniq")  # saved models refer to it by this name
class ResidualBlock(L.Layer):
    """conv-bn-relu-conv-bn plus the input, then relu (same channels and size)."""

    def __init__(self, kernel: int = 3, **kw):
        super().__init__(**kw)
        self.kernel = kernel

    def build(self, input_shape):
        c = input_shape[-1]
        self.c1, self.b1 = L.Conv2D(c, self.kernel, padding="same"), L.BatchNormalization()
        self.c2, self.b2 = L.Conv2D(c, self.kernel, padding="same"), L.BatchNormalization()
        for layer in (self.c1, self.b1):
            layer.build(input_shape)
        self.c2.build(input_shape)
        self.b2.build(input_shape)

    def call(self, x, training=None):
        h = keras.ops.relu(self.b1(self.c1(x), training=training))
        return keras.ops.relu(self.b2(self.c2(h), training=training) + x)

    def get_config(self):
        return {**super().get_config(), "kernel": self.kernel}


@keras.saving.register_keras_serializable(package="kerniq")
class SelfAttention(L.Layer):
    def __init__(self, heads: int = 4, **kw):
        super().__init__(**kw)
        self.heads = heads

    def build(self, input_shape):
        f = input_shape[-1]
        self.mha = L.MultiHeadAttention(self.heads, key_dim=f // self.heads)
        self.mha.build(input_shape, input_shape)

    def call(self, x):
        return self.mha(x, x)

    def get_config(self):
        return {**super().get_config(), "heads": self.heads}


def keras_input_shape(input_shape: list[int]) -> tuple[int, ...]:
    return (input_shape[1], input_shape[2], input_shape[0]) if len(input_shape) == 3 else tuple(input_shape)


def build(layers: list[dict], input_shape: list[int], n_outputs: int, task: str, init: str = "default") -> keras.Sequential:
    infer(layers, input_shape, n_outputs)  # same validation and error messages as the builder
    ki = INITS.get(init or "default", "glorot_uniform")
    mods: list = [keras.Input(shape=keras_input_shape(input_shape))]
    for layer in layers:
        p = layer.get("params") or {}
        kind = layer["type"]
        if kind == "dense":
            mods.append(L.Dense(int(p.get("units", 64)), use_bias=bool(p.get("bias", True)), kernel_initializer=ki))
        elif kind == "output":
            mods.append(L.Dense(n_outputs, kernel_initializer=ki))  # logits; the loss applies softmax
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
            mods.append(L.Conv2D(int(p.get("filters", 32)), int(p.get("kernel", 3)), strides=int(p.get("stride", 1)), padding=p.get("padding", "same"),
                                 kernel_initializer=ki))
        elif kind == "maxpool2d":
            mods.append(L.MaxPooling2D(int(p.get("pool", 2))))
        elif kind == "avgpool2d":
            mods.append(L.AveragePooling2D(int(p.get("pool", 2))))
        elif kind in ("global_avg_pool", "global_max_pool"):
            image = len(shape_before(layers, layer, input_shape, n_outputs)) == 3
            pool = {(True, True): L.GlobalAveragePooling2D, (True, False): L.GlobalAveragePooling1D,
                    (False, True): L.GlobalMaxPooling2D, (False, False): L.GlobalMaxPooling1D}[(kind == "global_avg_pool", image)]
            mods.append(pool())
        elif kind == "residual_block":
            mods.append(ResidualBlock(int(p.get("kernel", 3))))
        elif kind == "dropout2d":
            mods.append(L.SpatialDropout2D(float(p.get("rate", 0.1))))
        elif kind == "to_sequence":
            mods.append(L.Reshape((shape_before(layers, layer, input_shape, n_outputs)[0], 1)))
        elif kind == "conv1d":
            mods.append(L.Conv1D(int(p.get("filters", 32)), int(p.get("kernel", 3)), strides=int(p.get("stride", 1)), padding=p.get("padding", "same"),
                                 kernel_initializer=ki))
        elif kind == "maxpool1d":
            mods.append(L.MaxPooling1D(int(p.get("pool", 2))))
        elif kind == "avgpool1d":
            mods.append(L.AveragePooling1D(int(p.get("pool", 2))))
        elif kind == "attention":
            mods.append(SelfAttention(int(p.get("heads", 4))))
        elif kind == "embedding":
            mods.append(L.Embedding(int(p.get("vocab", 10000)), int(p.get("dim", 64))))
        elif kind in ("lstm", "gru", "simple_rnn"):
            cls = {"lstm": L.LSTM, "gru": L.GRU, "simple_rnn": L.SimpleRNN}[kind]
            rnn = cls(int(p.get("units", 64)), return_sequences=bool(p.get("return_sequences", False)))
            mods.append(L.Bidirectional(rnn) if p.get("bidirectional") else rnn)
    return keras.Sequential(mods)


def shape_before(layers: list[dict], layer: dict, input_shape: list[int], n_outputs: int) -> list[int]:
    """The (channels-first) shape a layer receives, from the shared shape inference."""
    i = next(j for j, x in enumerate(layers) if x is layer)
    return list(input_shape) if i == 0 else infer(layers, input_shape, n_outputs)["layers"][i - 1]["shape"]

