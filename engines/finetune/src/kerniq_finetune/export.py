"""Exports for fine-tuned models: merged Hugging Face folder (safetensors) and GGUF (via llama.cpp's converter)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def merged(adapter_dir: Path, base: str, out: Path) -> Path:
    """Fold a LoRA adapter into the base weights and save a standalone model."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from kerniq_finetune.models import load_tokenizer

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    model = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    model.save_pretrained(str(out), safe_serialization=True)
    load_tokenizer(adapter_dir).save_pretrained(str(out))
    return out


def gguf(model_dir: Path, out_file: Path, outtype: str = "f16") -> Path:
    """Convert a full Hugging Face model folder to GGUF with llama.cpp's convert_hf_to_gguf.py."""
    root = os.environ.get("KERNIQ_LLAMA_CPP", "/opt/llama.cpp")
    script = Path(root) / "convert_hf_to_gguf.py"
    if not script.exists():
        raise ValueError(f"GGUF export needs llama.cpp's converter at {script}; it is installed in the fine-tuning worker image")
    if outtype not in ("f16", "bf16", "q8_0", "f32"):
        raise ValueError("GGUF type must be f16, bf16, q8_0 or f32 (smaller quantizations need llama.cpp's quantize tool)")
    res = subprocess.run([sys.executable, str(script), str(model_dir), "--outfile", str(out_file), "--outtype", outtype],
                         capture_output=True, text=True, timeout=6 * 3600)
    if res.returncode != 0 or not out_file.exists():
        raise ValueError("GGUF conversion failed: " + (res.stderr or res.stdout)[-1500:])
    return out_file
