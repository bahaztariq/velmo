"""Fine-tuning dataset formats, shared by the API (preview, validation) and the fine-tuning worker.

Every row is turned into one of the record shapes TRL trains on:

  sft, conversational      {"messages": [{"role", "content"}, ...]}
  sft, prompt/completion   {"prompt": [user turn(s)], "completion": [assistant turn]}   (loss on the answer only)
  sft, plain text          {"text": "..."}
  dpo (preference)         {"prompt": [...], "chosen": [...], "rejected": [...]}

Pure Python, no ML imports.
"""

from __future__ import annotations

import math

FORMATS = {
    "auto": "Detect from the column names",
    "chat": "Conversations: a 'messages' or 'conversations' column of turns",
    "alpaca": "Instruction, optional input, and output columns",
    "prompt_completion": "A prompt column and an answer column",
    "text": "One text column, trained on as-is",
    "preference": "Prompt, chosen and rejected answers (for DPO)",
}

ANSWER_COLUMNS = ("completion", "response", "answer", "output", "target")
PROMPT_COLUMNS = ("prompt", "question", "query", "input", "instruction")
TEXT_COLUMNS = ("text", "content", "document", "body")
SHAREGPT_ROLES = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "bot": "assistant",
                  "model": "assistant", "system": "system", "tool": "tool"}


# ------------------------------------------------------------------ choices and defaults (the worker uses these too)

METHODS = {"sft": "Supervised fine-tuning: learn to answer like the examples",
           "dpo": "Direct preference optimization: prefer the chosen answer over the rejected one"}
TECHNIQUES = {"lora": "LoRA: train a small adapter on top of frozen weights",
              "qlora": "QLoRA: LoRA on a 4-bit quantized model, for big models on small GPUs (NVIDIA only)",
              "full": "Full fine-tuning: update every weight (needs the most memory)"}
BACKENDS = {"transformers": "Hugging Face Transformers + PEFT + TRL (CPU or GPU)",
            "unsloth": "Unsloth: faster and lighter on NVIDIA GPUs"}
TRAINING_DEFAULTS = {"epochs": 1, "max_steps": 0, "lr": 2e-4, "batch_size": 2, "grad_accum": 4, "max_length": 1024, "warmup_ratio": 0.03,
                     "scheduler": "cosine", "weight_decay": 0.0, "optimizer": "adamw_torch", "gradient_checkpointing": True, "packing": False,
                     "logging_steps": 5, "save_steps": 100, "eval_steps": 0, "beta": 0.1, "dpo_loss": "sigmoid", "max_grad_norm": 1.0}
LORA_DEFAULTS = {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear", "rslora": False, "dora": False}
OPTIMIZERS = ["adamw_torch", "adamw_torch_fused", "adafactor", "sgd", "adamw_8bit", "paged_adamw_8bit", "paged_adamw_32bit"]
GPU_ONLY_OPTIMIZERS = {"adamw_8bit", "paged_adamw_8bit", "paged_adamw_32bit", "adamw_torch_fused"}
SCHEDULERS = ["cosine", "linear", "constant", "constant_with_warmup", "cosine_with_restarts", "polynomial", "inverse_sqrt"]
DPO_LOSSES = ["sigmoid", "hinge", "ipo", "robust", "bco_pair", "sppo_hard", "nca_pair"]


def validate(cfg: dict) -> list[str]:
    """Problems with a fine-tuning config, as messages (empty when it's fine)."""
    errs = []
    method, technique, backend = cfg.get("method", "sft"), cfg.get("technique", "lora"), cfg.get("backend", "transformers")
    if method not in METHODS:
        errs.append(f"Method must be one of {', '.join(METHODS)}")
    if technique not in TECHNIQUES:
        errs.append(f"Technique must be one of {', '.join(TECHNIQUES)}")
    if backend not in BACKENDS:
        errs.append(f"Backend must be one of {', '.join(BACKENDS)}")
    t = {**TRAINING_DEFAULTS, **(cfg.get("training") or {})}
    lo = {**LORA_DEFAULTS, **(cfg.get("lora") or {})}
    checks = [
        (t["optimizer"] in OPTIMIZERS, f"Optimizer must be one of {', '.join(OPTIMIZERS)}"),
        (t["scheduler"] in SCHEDULERS, f"Scheduler must be one of {', '.join(SCHEDULERS)}"),
        (t["dpo_loss"] in DPO_LOSSES, f"DPO loss must be one of {', '.join(DPO_LOSSES)}"),
        (0 < float(t["lr"]) <= 1, "Learning rate must be above 0 and at most 1"),
        (1 <= int(t["batch_size"]) <= 1024, "Batch size must be between 1 and 1024"),
        (1 <= int(t["grad_accum"]) <= 1024, "Gradient accumulation must be between 1 and 1024"),
        (0 < float(t["epochs"]) <= 100, "Epochs must be above 0 and at most 100"),
        (0 <= int(t["max_steps"]) <= 1_000_000, "Max steps must be 0 (use epochs) or a positive number"),
        (32 <= int(t["max_length"]) <= 131072, "Max length must be between 32 and 131072 tokens"),
        (0 <= float(t["warmup_ratio"]) < 1, "Warmup must be a share between 0 and 1"),
        (0 < float(t["beta"]) <= 10, "DPO beta must be above 0"),
        (1 <= int(lo["r"]) <= 1024, "LoRA rank must be between 1 and 1024"),
        (1 <= int(lo["alpha"]) <= 4096, "LoRA alpha must be between 1 and 4096"),
        (0 <= float(lo["dropout"]) < 1, "LoRA dropout must be between 0 and 1"),
    ]
    errs += [msg for ok, msg in checks if not ok]
    return errs


class FormatError(ValueError):
    pass


def detect(columns: list[str], method: str = "sft") -> str:
    cols = {c.lower() for c in columns}
    if method == "dpo" or {"chosen", "rejected"} <= cols:
        if {"chosen", "rejected"} <= cols:
            return "preference"
        raise FormatError("DPO needs 'chosen' and 'rejected' columns (and usually 'prompt')")
    if "messages" in cols or "conversations" in cols:
        return "chat"
    if "instruction" in cols and "output" in cols:
        return "alpaca"
    if any(c in cols for c in PROMPT_COLUMNS) and any(c in cols for c in ANSWER_COLUMNS):
        return "prompt_completion"
    if any(c in cols for c in TEXT_COLUMNS):
        return "text"
    raise FormatError("Couldn't tell the format from the columns " + ", ".join(sorted(columns)[:12]) +
                      ". Choose the format and the columns to use.")


def _find(row: dict, names: tuple[str, ...], override: str | None = None) -> str | None:
    if override:
        return override if override in row else None
    lower = {k.lower(): k for k in row}
    return next((lower[n] for n in names if n in lower), None)


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip())


def _turns(value, system: str = "") -> list[dict]:
    if isinstance(value, str):
        raise FormatError("The messages column holds text, not a list of turns")
    turns = []
    for t in value or []:
        if not isinstance(t, dict):
            raise FormatError("Each turn must be an object with a role and content")
        role = t.get("role") or SHAREGPT_ROLES.get(str(t.get("from", "")).lower())
        content = t.get("content", t.get("value"))
        if role not in ("system", "user", "assistant", "tool") or content is None:
            raise FormatError(f"A turn needs a role (system, user, assistant) and content; got {sorted(t)}")
        turns.append({"role": role, "content": str(content)})
    if system and not (turns and turns[0]["role"] == "system"):
        turns.insert(0, {"role": "system", "content": system})
    return turns


def _as_turns(value, role: str) -> list[dict]:
    if isinstance(value, list):
        return _turns(value)
    return [{"role": role, "content": str(value)}]


def to_record(row: dict, fmt: str, columns: dict | None = None, system: str = "") -> dict | None:
    """One training record, or None for a row with an empty field (skipped and counted)."""
    c = columns or {}
    if fmt == "chat":
        key = _find(row, ("messages", "conversations"), c.get("messages"))
        if key is None:
            raise FormatError("No 'messages' or 'conversations' column")
        turns = _turns(row[key], system)
        if not any(t["role"] == "assistant" for t in turns):
            return None
        return {"messages": turns}
    if fmt == "alpaca":
        ik, xk, ok = _find(row, ("instruction",), c.get("instruction")), _find(row, ("input",), c.get("input")), _find(row, ("output",), c.get("output"))
        if ik is None or ok is None:
            raise FormatError("Alpaca format needs 'instruction' and 'output' columns")
        if _blank(row[ik]) or _blank(row[ok]):
            return None
        prompt = str(row[ik]) + ("" if xk is None or _blank(row[xk]) else "\n\n" + str(row[xk]))
        return _pc(prompt, str(row[ok]), system)
    if fmt == "prompt_completion":
        pk, ak = _find(row, PROMPT_COLUMNS, c.get("prompt")), _find(row, ANSWER_COLUMNS, c.get("completion"))
        if pk is None or ak is None:
            raise FormatError("Prompt/answer format needs a prompt column and an answer column")
        if _blank(row[pk]) or _blank(row[ak]):
            return None
        return _pc(row[pk], row[ak], system)
    if fmt == "text":
        tk = _find(row, TEXT_COLUMNS, c.get("text"))
        if tk is None:
            raise FormatError("Plain text format needs a 'text' column (or choose one)")
        return None if _blank(row[tk]) else {"text": str(row[tk])}
    if fmt == "preference":
        pk = _find(row, ("prompt", "question", "instruction"), c.get("prompt"))
        ck, rk = _find(row, ("chosen",), c.get("chosen")), _find(row, ("rejected",), c.get("rejected"))
        if ck is None or rk is None:
            raise FormatError("Preference format needs 'chosen' and 'rejected' columns")
        if _blank(row[ck]) or _blank(row[rk]):
            return None
        prompt = [] if pk is None or _blank(row[pk]) else _as_turns(row[pk], "user")
        if system:
            prompt = [{"role": "system", "content": system}, *prompt]
        return {"prompt": prompt, "chosen": _as_turns(row[ck], "assistant"), "rejected": _as_turns(row[rk], "assistant")}
    raise FormatError(f"Unknown format {fmt!r}")


def _pc(prompt, answer, system: str) -> dict:
    turns = ([{"role": "system", "content": system}] if system else []) + _as_turns(prompt, "user")
    return {"prompt": turns, "completion": _as_turns(answer, "assistant")}


def convert(rows: list[dict], fmt: str = "auto", columns: dict | None = None, method: str = "sft", system: str = "") -> tuple[str, list[dict], int]:
    """Returns (format used, records, rows skipped for empty fields)."""
    if not rows:
        raise FormatError("The dataset has no rows")
    if fmt == "auto":
        fmt = detect(list(rows[0].keys()), method)
    if method == "dpo" and fmt != "preference":
        raise FormatError("DPO trains on preference data: prompt, chosen and rejected columns")
    if method == "sft" and fmt == "preference":
        raise FormatError("Preference data (chosen/rejected) is for DPO. Pick DPO, or a different format for SFT.")
    out, skipped = [], 0
    for row in rows:
        rec = to_record(row, fmt, columns, system)
        if rec is None:
            skipped += 1
        else:
            out.append(rec)
    if not out:
        raise FormatError("Every row had an empty prompt or answer")
    return fmt, out, skipped


# ------------------------------------------------------------------ memory estimates

def memory_estimate_gb(params_billion: float, technique: str, max_length: int = 1024, batch_size: int = 1) -> float:
    """Rough GPU memory for training, in GB. Weights + optimizer state + a simple activation term.

    full:   bf16 weights and grads, fp32 AdamW moments and master copy (about 16 bytes per parameter)
    lora:   bf16 frozen weights, a small trainable adapter
    qlora:  4-bit frozen weights (about 0.55 bytes per parameter incl. quantization constants)
    These are estimates for planning, not guarantees.
    """
    p = max(params_billion, 0.0)
    per_param = {"full": 16.0, "lora": 2.0, "qlora": 0.55}[technique]
    activations = 0.25 * p ** 0.5 * (max_length / 1024) * batch_size  # grows with sequence and batch, sub-linear in size
    return round(p * per_param + activations + 1.0, 1)  # + ~1 GB CUDA context and buffers


# ------------------------------------------------------------------ bounded preview reading (API side, no pandas)

def preview_rows(path, fmt: str, limit: int = 200) -> list[dict]:
    """The first `limit` rows of a dataset file, for the format preview. Same rules as the worker's reader."""
    import json
    from pathlib import Path

    path = Path(path)
    if fmt == "jsonl":
        rows = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
                    if len(rows) >= limit:
                        break
        return rows
    if fmt == "json":
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else data.get("data") or data.get("rows") or []
        return rows[:limit]
    if fmt == "text":
        blocks = path.read_text(encoding="utf-8").split("\n\n")
        return [{"text": b.strip()} for b in blocks if b.strip()][:limit]
    if fmt in ("csv", "tsv"):
        import pyarrow.csv as pacsv

        opts = pacsv.ParseOptions(delimiter="\t" if fmt == "tsv" else ",", newlines_in_values=True)
        with pacsv.open_csv(path, parse_options=opts) as reader:
            rows: list[dict] = []
            for batch in reader:
                rows.extend(batch.to_pylist())
                if len(rows) >= limit:
                    break
        return rows[:limit]
    if fmt == "parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        return next(pf.iter_batches(batch_size=limit)).to_pylist() if pf.metadata.num_rows else []
    if fmt == "excel":
        from openpyxl import load_workbook

        ws = load_workbook(path, read_only=True).active
        it = ws.iter_rows(values_only=True)
        header = [str(h) for h in next(it, ())]
        return [dict(zip(header, r, strict=False)) for _, r in zip(range(limit), it, strict=False)]
    raise FormatError(f"Fine-tuning reads JSONL, JSON, CSV, TSV, Parquet, Excel or text files, not {fmt}")
