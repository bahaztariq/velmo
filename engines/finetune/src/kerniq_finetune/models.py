"""Download, cache and inspect pretrained models; load them for training or chat."""

from __future__ import annotations

import json
import os
from pathlib import Path

from kerniq_api.config import get_settings

CHATML = ("{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>' + '\n' }}{% endfor %}"
          "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")


def cache_dir() -> Path:
    d = get_settings().data_dir / "models" / "huggingface"
    d.mkdir(parents=True, exist_ok=True)
    return d


def download(repo_id: str, revision: str = "") -> Path:
    """Fetch a Hugging Face model repo (weights, config, tokenizer) into the shared cache. Public repos need no token."""
    from huggingface_hub import snapshot_download

    token = os.environ.get("KERNIQ_HF_TOKEN") or None
    path = snapshot_download(repo_id, revision=revision or None, cache_dir=cache_dir(), token=token,
                             allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "tokenizer*", "*.tiktoken"])
    return Path(path)


def inspect(path: Path) -> dict:
    """Architecture facts used for compatibility checks, read from config.json and weight headers (no weights loaded)."""
    cfg_file = path / "config.json"
    if not cfg_file.exists():
        raise ValueError(f"{path} has no config.json, so it isn't a Transformers model folder")
    cfg = json.loads(cfg_file.read_text())
    info = {"architectures": cfg.get("architectures") or [], "model_type": cfg.get("model_type", ""),
            "context_length": cfg.get("max_position_embeddings"), "vocab_size": cfg.get("vocab_size"),
            "has_chat_template": _has_chat_template(path), "params": _count_params(path)}
    arch = " ".join(info["architectures"])
    info["causal_lm"] = "CausalLM" in arch or "ForConditionalGeneration" in arch
    info["vision"] = "ForConditionalGeneration" in arch or "vision_config" in cfg
    return info


def _has_chat_template(path: Path) -> bool:
    if (path / "chat_template.jinja").exists() or (path / "chat_template.json").exists():
        return True
    tok = path / "tokenizer_config.json"
    return tok.exists() and bool(json.loads(tok.read_text()).get("chat_template"))


def _count_params(path: Path) -> int | None:
    from safetensors import safe_open

    files = sorted(path.glob("*.safetensors"))
    if not files:
        return None
    total = 0
    for f in files:
        with safe_open(str(f), framework="pt") as st:
            for k in st.keys():
                shape = st.get_slice(k).get_shape()
                n = 1
                for d in shape:
                    n *= d
                total += n
    return total


def device_kind() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(path: str | Path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(path))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    if not getattr(tok, "chat_template", None):
        tok.chat_template = CHATML  # base models have no template; ChatML is a common neutral choice
    return tok


def load_for_chat(base: str, adapter: str | None = None):
    """Base model, plus a LoRA adapter when given, in eval mode."""
    import torch
    from transformers import AutoModelForCausalLM

    dev = device_kind()
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return model.to(dev).eval()


def generate(model, tok, messages: list[dict], max_new_tokens: int = 200, temperature: float = 0.7, top_p: float = 0.95) -> str:
    import torch

    ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    ids = {k: v.to(model.device) for k, v in ids.items()}
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=temperature > 0, temperature=temperature if temperature > 0 else None,
                             top_p=top_p if temperature > 0 else None, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
