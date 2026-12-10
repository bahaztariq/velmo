"""GPU-aware placement, done by the worker just before a run starts.

  * resources.device: "auto" (default), "cpu", or a GPU index ("0", "1", ...)
  * resources.min_free_gb: wait until a GPU has this much free memory (fine-tuning fills it from its estimate)

"auto" picks the GPU with the most free memory. The choice is applied with CUDA_VISIBLE_DEVICES, so the
frameworks see only that GPU. GPU workers run one task per child process (KERNIQ_MAX_TASKS_PER_CHILD=1),
so every run starts with CUDA uninitialised and the choice always takes effect.
"""

from __future__ import annotations

import os
import time

from kerniq_api import gpu

WAIT_POLL_S = 10


def free_gb(g: dict) -> float:
    total, used = g.get("memory_total_mb") or 0, g.get("memory_used_mb") or 0
    return max(0.0, (total - used) / 1024)


def choose(gpus: list[dict] | None, device: str = "auto", min_free_gb: float = 0) -> tuple[str | None, str]:
    """Returns (CUDA_VISIBLE_DEVICES value or None to wait, explanation)."""
    device = str(device or "auto")
    if device == "cpu":
        return "", "CPU only, as chosen"
    if not gpus:
        if device not in ("auto",):
            raise ValueError(f"GPU {device} was requested, but this worker has no NVIDIA GPU")
        return "", "No GPU on this worker; running on the CPU"
    if device != "auto":
        match = [g for g in gpus if str(g["index"]) == device]
        if not match:
            raise ValueError(f"GPU {device} doesn't exist on this worker (it has {', '.join(str(g['index']) for g in gpus)})")
        g = match[0]
        if free_gb(g) < min_free_gb:
            return None, f"Waiting for GPU {device} to have {min_free_gb:.1f} GB free (now {free_gb(g):.1f} GB)"
        return str(g["index"]), f"GPU {g['index']} ({g['name']}), as chosen"
    best = max(gpus, key=free_gb)
    if free_gb(best) < min_free_gb:
        return None, f"Waiting for a GPU with {min_free_gb:.1f} GB free (most free now: {free_gb(best):.1f} GB on GPU {best['index']})"
    return str(best["index"]), f"GPU {best['index']} ({best['name']}), the one with the most free memory ({free_gb(best):.1f} GB)"


def place(run, max_wait_s: float = 6 * 3600) -> dict:
    """Pick the device for this run, waiting (cancellable) for memory if needed. Returns what was chosen."""
    res = (run.config or {}).get("resources") or {}
    device, need = str(res.get("device", "auto")), float(res.get("min_free_gb") or 0)
    if device == "auto" and not need and not os.environ.get("NVIDIA_VISIBLE_DEVICES") and not _has_smi():
        return {"device": "cpu", "reason": "No GPU on this worker; running on the CPU"}
    started = time.monotonic()
    while True:
        value, why = choose(gpu.sample(), device, need)
        if value is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = value
            return {"device": f"cuda:{value}" if value else "cpu", "reason": why}
        if time.monotonic() - started > max_wait_s:
            raise TimeoutError(why.replace("Waiting for", "Gave up waiting for"))
        run.progress(0.0, why)  # raises if the run is cancelled meanwhile
        time.sleep(WAIT_POLL_S)


def _has_smi() -> bool:
    import shutil

    return shutil.which("nvidia-smi") is not None
