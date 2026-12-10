"""Export a trained network to TorchScript, ONNX or SafeTensors."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from kerniq_torch.train import load_bundle


def example_input(bundle) -> torch.Tensor:
    shape = bundle["input_shape"]
    if bundle["layers"][0]["type"] == "embedding":
        return torch.zeros(1, *shape, dtype=torch.long)
    return torch.zeros(1, *shape)


def to_torchscript(model_path: Path, out: Path) -> Path:
    model, bundle = load_bundle(model_path)
    torch.jit.trace(model, example_input(bundle)).save(str(out))
    return out


def to_onnx(model_path: Path, out: Path) -> Path:
    model, bundle = load_bundle(model_path)
    torch.onnx.export(model, (example_input(bundle),), str(out), input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}}, dynamo=False)
    return out


def to_safetensors(model_path: Path, out: Path) -> Path:
    from safetensors.torch import save_file

    model, bundle = load_bundle(model_path)
    spec = {"layers": bundle["layers"], "input_shape": bundle["input_shape"], "n_outputs": bundle["n_outputs"], "task": bundle["task"],
            "classes": bundle["meta"].get("classes")}
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out), metadata={"kerniq_spec": json.dumps(spec)})
    return out


EXPORTERS = {"torchscript": (to_torchscript, ".torchscript.pt"), "onnx": (to_onnx, ".onnx"), "safetensors": (to_safetensors, ".safetensors")}
