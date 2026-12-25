"""NVIDIA GPU sampling via nvidia-smi (shared by the monitor service and tests)."""

import shutil
import subprocess

FIELDS = ["index", "name", "uuid", "utilization.gpu", "memory.used", "memory.total",
          "temperature.gpu", "power.draw", "power.limit", "driver_version"]


def _num(v: str) -> float | None:
    try:
        return float(v)
    except ValueError:  # "[N/A]", "[Not Supported]"
        return None


def parse(output: str) -> list[dict]:
    gpus = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(FIELDS):
            continue
        r = dict(zip(FIELDS, parts, strict=True))
        gpus.append({
            "index": int(r["index"]), "name": r["name"], "uuid": r["uuid"],
            "utilization_pct": _num(r["utilization.gpu"]),
            "memory_used_mb": _num(r["memory.used"]), "memory_total_mb": _num(r["memory.total"]),
            "temperature_c": _num(r["temperature.gpu"]),
            "power_w": _num(r["power.draw"]), "power_limit_w": _num(r["power.limit"]),
            "driver": r["driver_version"],
        })
    return gpus


def sample() -> list[dict] | None:
    """Current GPU stats, or None if nvidia-smi isn't available here."""
    if not shutil.which("nvidia-smi"):
        return None
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={','.join(FIELDS)}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10, check=True).stdout
    return parse(out)
