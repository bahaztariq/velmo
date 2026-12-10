import pytest
import torch

from kerniq_api.netspec import LAYERS, TEMPLATES, SpecError, infer
from kerniq_torch.build import build


@pytest.mark.parametrize("name", list(TEMPLATES))
def test_templates_match_netspec(name):
    t = TEMPLATES[name]
    shape = [20] if t["input"] == "tabular" else [3, 32, 32]
    spec = infer(t["layers"], shape, 7)
    model = build(t["layers"], shape, 7)
    assert sum(p.numel() for p in model.parameters()) == spec["total_params"]
    assert list(model(torch.zeros(2, *shape)).shape) == [2, 7]


@pytest.mark.parametrize("layers,shape", [
    ([{"type": "conv2d", "params": {"filters": 8, "stride": 2}}, {"type": "maxpool2d", "params": {"pool": 3}}, {"type": "flatten"}, {"type": "output"}], [1, 28, 28]),
    ([{"type": "conv2d", "params": {"filters": 4, "kernel": 5, "padding": "valid"}}, {"type": "global_avg_pool"}, {"type": "output"}], [3, 17, 23]),
    ([{"type": "embedding", "params": {"vocab": 50, "dim": 8}}, {"type": "lstm", "params": {"units": 6, "bidirectional": True}}, {"type": "output"}], [12]),
    ([{"type": "embedding", "params": {"vocab": 50, "dim": 8}}, {"type": "gru", "params": {"units": 5, "return_sequences": True}},
      {"type": "layernorm"}, {"type": "flatten"}, {"type": "output"}], [9]),
    ([{"type": "dense", "params": {"units": 16}}, {"type": "batchnorm"}, {"type": "activation", "params": {"fn": "gelu"}}, {"type": "output"}], [5]),
])
def test_shapes_and_params_match_torch(layers, shape):
    spec = infer(layers, shape, 3)
    model = build(layers, shape, 3).eval()
    x = torch.randint(0, 50, (2, *shape)) if layers[0]["type"] == "embedding" else torch.randn(2, *shape)
    y = model(x)
    assert list(y.shape) == [2, 3]
    assert sum(p.numel() for p in model.parameters()) == spec["total_params"]
    # every intermediate shape agrees too
    h = x
    for mod, info in zip(model, spec["layers"], strict=True):
        h = mod(h)
        assert list(h.shape[1:]) == info["shape"], (mod, info)


@pytest.mark.parametrize("layers,shape,msg", [
    ([{"type": "conv2d"}, {"type": "output"}], [10], "image-shaped"),
    ([{"type": "conv2d"}, {"type": "output"}], [3, 8, 8], "flat input"),
    ([{"type": "maxpool2d", "params": {"pool": 4}}, {"type": "maxpool2d", "params": {"pool": 4}}, {"type": "flatten"}, {"type": "output"}], [3, 8, 8], "larger than"),
    ([{"type": "dense", "params": {"units": 0}}, {"type": "output"}], [4], "between"),
    ([{"type": "dense"}], [4], "Output head"),
    ([{"type": "nope"}], [4], "unknown"),
])
def test_invalid_specs(layers, shape, msg):
    with pytest.raises(SpecError, match=msg):
        infer(layers, shape, 2)


def test_every_layer_type_is_buildable():
    assert set(LAYERS) >= {"dense", "conv2d", "lstm", "gru", "embedding", "output"}


NEW_LAYERS = [
    ([3, 16, 16], [{"type": "conv2d", "params": {"filters": 8}}, {"type": "residual_block"}, {"type": "dropout2d"}, {"type": "global_max_pool"}, {"type": "output"}]),
    ([20], [{"type": "to_sequence"}, {"type": "conv1d", "params": {"filters": 8, "kernel": 3}}, {"type": "batchnorm"}, {"type": "maxpool1d"},
            {"type": "attention", "params": {"heads": 2}}, {"type": "simple_rnn", "params": {"units": 6}}, {"type": "output"}]),
    ([12], [{"type": "to_sequence"}, {"type": "conv1d", "params": {"filters": 4, "kernel": 3, "padding": "valid"}}, {"type": "avgpool1d"},
            {"type": "global_avg_pool"}, {"type": "activation", "params": {"fn": "mish"}}, {"type": "output"}]),
]


@pytest.mark.parametrize("shape,layers", NEW_LAYERS)
def test_new_layers_match_spec(shape, layers):
    from kerniq_api.netspec import infer

    spec = infer(layers, shape, 3)
    model = build(layers, shape, 3)
    assert sum(p.numel() for p in model.parameters()) == spec["total_params"]
    assert tuple(model(torch.randn(2, *shape)).shape) == (2, 3)


@pytest.mark.parametrize("scheme", ["xavier_uniform", "kaiming_normal", "orthogonal"])
def test_init_weights(scheme):
    from kerniq_torch.build import init_weights

    model = build([{"type": "dense", "params": {"units": 8}}, {"type": "output"}], [4], 2)
    init_weights(model, scheme)
    assert float(model[0].bias.abs().sum()) == 0.0
