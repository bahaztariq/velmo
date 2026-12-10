"""Fine-tuning runs: SFT or DPO, with LoRA, QLoRA or full fine-tuning, on Transformers + PEFT + TRL (or Unsloth on NVIDIA GPUs).

Live metrics go to the experiment record; checkpoints are saved during training so a paused or
interrupted run resumes from the last one. A run that fails never reports success.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

from kerniq_api.models import ArtifactKind, RunStatus
from kerniq_api.runtime import Paused, Run, checkpoint_dir, experiment_dir
from kerniq_finetune.data import load_records
from kerniq_finetune.models import device_kind, generate, load_tokenizer

DEFAULTS = {"epochs": 1, "max_steps": 0, "lr": 2e-4, "batch_size": 2, "grad_accum": 4, "max_length": 1024, "warmup_ratio": 0.03,
            "scheduler": "cosine", "weight_decay": 0.0, "optimizer": "adamw_torch", "gradient_checkpointing": True, "packing": False,
            "logging_steps": 5, "save_steps": 100, "eval_steps": 0, "beta": 0.1, "dpo_loss": "sigmoid", "max_grad_norm": 1.0}
LORA_DEFAULTS = {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear", "rslora": False, "dora": False}


def _lora_config(cfg: dict):
    from peft import LoraConfig

    lo = {**LORA_DEFAULTS, **(cfg.get("lora") or {})}
    targets = lo["target_modules"]
    if isinstance(targets, str) and targets != "all-linear":
        targets = [t.strip() for t in targets.split(",") if t.strip()]
    return LoraConfig(r=int(lo["r"]), lora_alpha=int(lo["alpha"]), lora_dropout=float(lo["dropout"]), target_modules=targets,
                      use_rslora=bool(lo["rslora"]), use_dora=bool(lo["dora"]), bias="none", task_type="CAUSAL_LM")


def _check_hardware(technique: str, backend: str, dev: str) -> None:
    if technique == "qlora" and dev != "cuda":
        raise ValueError("QLoRA loads the model in 4-bit with bitsandbytes, which needs an NVIDIA GPU. Use LoRA on this machine.")
    if backend == "unsloth" and dev != "cuda":
        raise ValueError("Unsloth needs an NVIDIA GPU. Choose the Transformers backend on this machine.")
    if technique == "qlora":
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            raise ValueError("bitsandbytes isn't installed in this worker image, so QLoRA isn't available") from None


def _load_model(base: str, technique: str, backend: str, dev: str, t: dict, cfg: dict):
    """Returns (model, tokenizer, peft_config or None). Unsloth applies the adapter itself."""
    import torch

    if backend == "unsloth":
        from unsloth import FastLanguageModel  # only in the GPU image

        model, tok = FastLanguageModel.from_pretrained(base, max_seq_length=int(t["max_length"]), load_in_4bit=technique == "qlora",
                                                       full_finetuning=technique == "full")
        if technique != "full":
            lo = {**LORA_DEFAULTS, **(cfg.get("lora") or {})}
            targets = lo["target_modules"] if lo["target_modules"] != "all-linear" else \
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            model = FastLanguageModel.get_peft_model(model, r=int(lo["r"]), lora_alpha=int(lo["alpha"]), lora_dropout=float(lo["dropout"]),
                                                     target_modules=targets, use_rslora=bool(lo["rslora"]),
                                                     use_gradient_checkpointing="unsloth" if t["gradient_checkpointing"] else False)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        return model, tok, None

    from transformers import AutoModelForCausalLM

    tok = load_tokenizer(base)
    kwargs: dict = {}
    if dev == "cuda":
        kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        kwargs["dtype"] = torch.float32
    if technique == "qlora":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                           bnb_4bit_compute_dtype=kwargs["dtype"])
    model = AutoModelForCausalLM.from_pretrained(base, **kwargs)
    if technique == "qlora":
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=bool(t["gradient_checkpointing"]))
    return model, tok, None if technique == "full" else _lora_config(cfg)


def _callback(run: Run, total_steps_hint: list[int]):
    from transformers import TrainerCallback

    class Live(TrainerCallback):
        paused = False

        def on_log(self, args, state, control, logs=None, **kw):
            logs = logs or {}
            vals = {}
            for src, dst in (("loss", "train_loss"), ("eval_loss", "eval_loss"), ("learning_rate", "lr"), ("grad_norm", "grad_norm"),
                             ("rewards/accuracies", "reward_accuracy"), ("rewards/margins", "reward_margin"), ("eval_rewards/accuracies", "eval_reward_accuracy")):
                if src in logs and logs[src] is not None and math.isfinite(float(logs[src])):
                    vals[dst] = float(logs[src])
            if "loss" in logs and not math.isfinite(float(logs["loss"])):
                raise FloatingPointError("Training loss became NaN or infinite. Lower the learning rate or check the data.")
            if "eval_loss" in vals:
                vals["eval_perplexity"] = math.exp(min(vals["eval_loss"], 50))
            if device_kind() == "cuda":
                import torch

                vals["gpu_memory_mb"] = torch.cuda.max_memory_allocated() / 2**20
            if vals:
                run.log_many(state.global_step, vals)

        def on_step_end(self, args, state, control, **kw):
            total = state.max_steps or total_steps_hint[0] or 1
            try:
                run.progress(0.05 + 0.85 * state.global_step / total, f"Step {state.global_step} of {total}")
            except Paused:
                self.paused = True
                control.should_save = True  # keep this step so Resume continues from it
                control.should_training_stop = True

    return Live()


def _last_checkpoint(ckpt: Path) -> str | None:
    steps = sorted((p for p in ckpt.glob("checkpoint-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[1]))
    return str(steps[-1]) if steps else None


def train(run: Run) -> None:
    import torch

    cfg = run.config
    method, technique, backend = cfg.get("method", "sft"), cfg.get("technique", "lora"), cfg.get("backend", "transformers")
    t = {**DEFAULTS, **(cfg.get("training") or {})}
    base = (cfg.get("base_model") or {}).get("path")
    if not base or not Path(base).exists():
        raise ValueError("The base model isn't on this server. Download it from the Models page first.")
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    dev = device_kind()
    _check_hardware(technique, backend, dev)

    run.progress(0.01, "Reading the dataset")
    path, fmt = run.dataset_path()
    used_format, records, skipped = load_records(path, fmt, cfg)
    from datasets import Dataset

    ds = Dataset.from_list(records).shuffle(seed=seed)
    eval_size = float((cfg.get("data") or {}).get("eval_size", 0.1))
    n_eval = int(round(len(ds) * eval_size)) if eval_size > 0 else 0
    if n_eval and len(ds) - n_eval < 1:
        raise ValueError("Not enough rows left for training after the evaluation split")
    train_ds, eval_ds = (ds.select(range(n_eval, len(ds))), ds.select(range(n_eval))) if n_eval else (ds, None)

    run.progress(0.03, f"Loading {Path(base).name}")
    model, tok, peft_config = _load_model(base, technique, backend, dev, t, cfg)

    ckpt = checkpoint_dir(run.exp)
    common = dict(output_dir=str(ckpt), num_train_epochs=float(t["epochs"]), max_steps=int(t["max_steps"]) or -1, learning_rate=float(t["lr"]),
                  per_device_train_batch_size=int(t["batch_size"]), per_device_eval_batch_size=int(t["batch_size"]),
                  gradient_accumulation_steps=int(t["grad_accum"]), warmup_steps=float(t["warmup_ratio"]), lr_scheduler_type=t["scheduler"],
                  weight_decay=float(t["weight_decay"]), optim=t["optimizer"], logging_steps=int(t["logging_steps"]), save_steps=int(t["save_steps"]),
                  save_total_limit=2, max_grad_norm=float(t["max_grad_norm"]), seed=seed, report_to="none", use_cpu=dev != "cuda",
                  bf16=dev == "cuda" and torch.cuda.is_bf16_supported(), fp16=dev == "cuda" and not torch.cuda.is_bf16_supported(),
                  gradient_checkpointing=bool(t["gradient_checkpointing"]) and dev == "cuda", max_length=int(t["max_length"]),
                  eval_strategy="steps" if eval_ds is not None else "no", eval_steps=int(t["eval_steps"]) or int(t["save_steps"]),
                  disable_tqdm=True)
    hint = [0]
    live = _callback(run, hint)
    if method == "dpo":
        from trl import DPOConfig, DPOTrainer

        args = DPOConfig(**common, beta=float(t["beta"]), loss_type=[t["dpo_loss"]])
        trainer = DPOTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, processing_class=tok,
                             peft_config=peft_config, callbacks=[live])
    else:
        from trl import SFTConfig, SFTTrainer

        args = SFTConfig(**common, packing=bool(t["packing"]))
        trainer = SFTTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, processing_class=tok,
                             peft_config=peft_config, callbacks=[live])
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    resume = _last_checkpoint(ckpt)
    if resume:
        run.log("resumed_at_step", int(resume.rsplit("-", 1)[1]), int(resume.rsplit("-", 1)[1]))
    run.running(f"{method.upper()} with {technique.upper() if technique != 'full' else 'full fine-tuning'} on {dev.upper()}, "
                f"{trainable:,} of {total:,} parameters trainable")
    out = trainer.train(resume_from_checkpoint=resume)
    if live.paused:
        raise Paused

    run.progress(0.92, "Evaluating")
    metrics = {"train_loss": float(out.training_loss), "steps": int(trainer.state.global_step), "trainable_parameters": trainable,
               "total_parameters": total, "train_rows": len(train_ds), "eval_rows": n_eval, "skipped_rows": skipped}
    if eval_ds is not None:
        ev = trainer.evaluate()
        metrics["eval_loss"] = float(ev["eval_loss"])
        metrics["eval_perplexity"] = math.exp(min(metrics["eval_loss"], 50))
        if "eval_rewards/accuracies" in ev:
            metrics["eval_reward_accuracy"] = float(ev["eval_rewards/accuracies"])
        run.log_many(trainer.state.global_step, {k: v for k, v in metrics.items() if k.startswith("eval_")})
    if not math.isfinite(metrics["train_loss"]):
        raise FloatingPointError("Training loss is NaN or infinite")

    run.progress(0.95, "Saving")
    dest = experiment_dir(run.exp) / ("adapter" if peft_config is not None or (backend == "unsloth" and technique != "full") else "model")
    trainer.save_model(str(dest))
    tok.save_pretrained(str(dest))
    fmt_name = "hf-adapter" if dest.name == "adapter" else "hf"
    run.artifact(dest, ArtifactKind.model, fmt_name, {"base_model": base, "technique": technique, "method": method, "format_used": used_format})

    samples = []
    prompts = [r.get("prompt") or r.get("messages", [])[:-1] for r in (eval_ds or train_ds).select(range(min(3, len(eval_ds or train_ds))))]
    gen_model = trainer.model.eval()
    for p in prompts:
        if p and isinstance(p, list):
            samples.append({"prompt": p, "output": generate(gen_model, tok, p, max_new_tokens=64, temperature=0.0)})
    results = {"format_used": used_format, "samples": samples, "device": dev, "base_model": base, "technique": technique, "method": method,
               "backend": backend, "max_length": int(t["max_length"])}
    run.complete(metrics, results)


def task_handler(experiment_id: str, task_id: str = "") -> None:
    from kerniq_api.runtime import run_training

    run_training(experiment_id, task_id, train)


__all__ = ["task_handler", "train", "RunStatus"]
