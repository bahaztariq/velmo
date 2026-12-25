"""Code Studio runs: a user's Python script executed on an engine worker, never in the API.

Every engine worker imports this module, so a script can run in any engine's environment
(classic ML, PyTorch, TensorFlow/Keras, fine-tuning) on the queue that serves it.

How a run is contained:
  * a separate Python process in its own session, in the run's own working folder
  * a minimal environment: the worker's database URL, secret key and tokens are not passed on
  * a wall-clock timeout, a CPU-time limit and an address-space (memory) limit
  * cancel stops the whole process group
It is process isolation inside the worker container, for a team that trusts each other's code.
It is not a sandbox against hostile code.
"""

from __future__ import annotations

import json
import os
import queue
import re
import resource
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from velmo_api.jobs import celery_app
from velmo_api.models import ArtifactKind, Dataset, DatasetVersion
from velmo_api.runtime import Cancelled, Run, experiment_dir, run_training, session

METRIC_PREFIX = "::velmo-metric::"
LOG_LIMIT = 5 * 1024 * 1024
MAX_OUTPUT_FILES = 200
SAFE_ENV = ("PATH", "LANG", "LC_ALL", "TZ", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "HF_HOME", "OMP_NUM_THREADS")

HELPER = '''"""Helpers for Velmo scripts: datasets, metrics and output files."""
import json as _json
import os as _os
from pathlib import Path as _Path

DATASETS = _json.loads(_os.environ.get("VELMO_DATASETS", "{}"))
OUTPUT_DIR = _Path(_os.environ.get("VELMO_OUTPUT_DIR", "outputs"))


def dataset_path(name=None):
    """Path of an attached dataset (the only one if name is left out)."""
    if not DATASETS:
        raise LookupError("No datasets are attached to this script")
    if name is None:
        if len(DATASETS) > 1:
            raise LookupError(f"Several datasets are attached; pick one of {sorted(DATASETS)}")
        name = next(iter(DATASETS))
    return _Path(DATASETS[name]["path"])


def load_dataset(name=None, **kwargs):
    """Read an attached tabular dataset into a pandas DataFrame."""
    import pandas as pd

    p = dataset_path(name)
    fmt = DATASETS[name or next(iter(DATASETS))]["format"]
    readers = {"csv": pd.read_csv, "tsv": lambda f, **k: pd.read_csv(f, sep="\\t", **k), "parquet": pd.read_parquet,
               "json": pd.read_json, "jsonl": lambda f, **k: pd.read_json(f, lines=True, **k), "excel": pd.read_excel}
    if fmt not in readers:
        raise ValueError(f"{fmt} datasets aren't tables; use dataset_path() instead")
    return readers[fmt](p, **kwargs)


def log_metric(name, value, step=0):
    """Record a number. It shows as a chart on the run page."""
    print("::velmo-metric::" + _json.dumps({"name": str(name), "value": float(value), "step": int(step)}), flush=True)


def output_path(filename):
    """Where to save a file you want to keep. Files here are listed and downloadable on the run page."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR / filename
'''


def _datasets(ids: list[str]) -> dict:
    out = {}
    with session() as s:
        for i in ids:
            ds = s.get(Dataset, uuid.UUID(str(i)))
            if ds is None:
                raise ValueError(f"Dataset {i} was deleted")
            v = s.query(DatasetVersion).filter(DatasetVersion.dataset_id == ds.id).order_by(DatasetVersion.version.desc()).first()
            out[ds.name] = {"path": v.storage_path, "format": ds.format.value, "version": v.version}
    return out


def _limits(memory_gb: float, cpu_seconds: int):
    def apply():
        mem = int(memory_gb * 1024 ** 3)
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 5))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


# A requirement as pip writes it: name, optional extras, optional version specifiers. No URLs, paths or options.
_REQ = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}(\[[A-Za-z0-9._,-]{1,100}\])?(\s*(==|>=|<=|~=|!=|>|<)\s*[A-Za-z0-9.*+!_-]{1,50}(\s*,\s*(==|>=|<=|~=|!=|>|<)\s*[A-Za-z0-9.*+!_-]{1,50})*)?$")


def check_requirement(req: str) -> str:
    req = req.strip()
    if not _REQ.match(req):
        raise ValueError(f"'{req[:60]}' isn't a package name with an optional version, like pandas==2.2 or scikit-image>=0.24")
    return req


def install_packages(packages: list[str], env: dict, log) -> Path:
    """Install wheels into a folder shared by runs that ask for the same packages; returns the folder.

    Only prebuilt wheels are accepted, so nothing from a package runs at install time, and the
    installer gets the same stripped environment as the script.
    """
    import hashlib

    reqs = sorted({check_requirement(p) for p in packages})
    key = hashlib.sha256(("\n".join(reqs) + sys.version).encode()).hexdigest()[:16]
    from velmo_api.config import get_settings

    root = get_settings().data_dir / "data" / "cache" / "pip" / key
    done = root / ".complete"
    if done.exists():
        log.write(f"[Velmo] Using cached packages: {', '.join(reqs)}\n")
        return root
    tmp = root.with_name(key + f".tmp-{os.getpid()}")
    tmp.mkdir(parents=True, exist_ok=True)
    log.write(f"[Velmo] Installing {', '.join(reqs)}\n")
    log.flush()
    cmd = ["uv", "pip", "install", "--python", sys.executable, "--target", str(tmp), "--only-binary", ":all:", *reqs]
    # Network settings the installer needs; none of these are the server's own secrets.
    net = {k: os.environ[k] for k in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
                                      "SSL_CERT_FILE", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL", "PIP_INDEX_URL") if k in os.environ}
    r = subprocess.run(cmd, env={**env, **net, "UV_NO_CACHE": "1"}, capture_output=True, text=True, timeout=900, check=False)
    log.write((r.stdout + r.stderr)[-20_000:])
    if r.returncode != 0:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError("Installing packages failed (only prebuilt wheels are allowed):\n" + (r.stderr or r.stdout).strip()[-2000:])
    (tmp / ".complete").write_text("\n".join(reqs))
    try:
        tmp.rename(root)
    except OSError:  # another run finished the same install first
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    return root


def execute(run: Run) -> None:
    cfg = run.config
    code = cfg.get("code") or ""
    if not code.strip():
        raise ValueError("The script is empty")
    timeout = int(cfg.get("timeout_s", 600))
    memory_gb = float(cfg.get("memory_gb", 4))
    work = experiment_dir(run.exp)
    outputs = work / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    (work / "script.py").write_text(code, encoding="utf-8")
    (work / "velmo.py").write_text(HELPER, encoding="utf-8")
    (work / "kerniq.py").write_text("from velmo import *  # the old name, for scripts written before the rename\n", encoding="utf-8")
    env = {k: os.environ[k] for k in SAFE_ENV if k in os.environ}
    env.update(HOME=str(work), PYTHONUNBUFFERED="1", MPLBACKEND="Agg", VELMO_OUTPUT_DIR=str(outputs),
               VELMO_DATASETS=json.dumps(_datasets(cfg.get("datasets") or [])))
    env.update(KERNIQ_OUTPUT_DIR=env["VELMO_OUTPUT_DIR"], KERNIQ_DATASETS=env["VELMO_DATASETS"])  # for older scripts
    log_path = work / "run.log"
    pre_log = ""
    if cfg.get("packages"):
        import io

        run.running("Installing packages")
        buf = io.StringIO()
        site = install_packages(cfg["packages"], {**env, "HOME": str(work)}, buf)
        pre_log = buf.getvalue() + "\n"
        env["PYTHONPATH"] = str(site)
    run.running("Running the script")
    started = time.monotonic()
    metrics_seen: dict[str, float] = {}
    written = 0
    # The worker's GPU/threads stay available; the parent environment (with its secrets) does not.
    proc = subprocess.Popen([sys.executable, "-u", "script.py"], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            start_new_session=True, text=True, errors="replace", bufsize=1,
                            preexec_fn=_limits(memory_gb, timeout))  # noqa: PLW1509 - prefork worker process, no threads yet
    lines: queue.Queue = queue.Queue()

    def pump():
        for ln in proc.stdout:
            lines.put(ln)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    reason = None
    tail: list[str] = []
    done = False
    with log_path.open("w", encoding="utf-8") as log:
        log.write(pre_log)
        last_check = 0.0
        while not done:
            try:
                line = lines.get(timeout=0.5)
            except queue.Empty:
                line = ""
            if line is None:
                done = True
            elif line.startswith(METRIC_PREFIX):
                try:
                    m = json.loads(line[len(METRIC_PREFIX):])
                    run.log(str(m["name"])[:100], int(m.get("step", 0)), float(m["value"]))
                    metrics_seen[str(m["name"])[:100]] = float(m["value"])
                except (ValueError, KeyError, TypeError):
                    pass
            elif line:
                tail = (tail + [line])[-40:]
                if written < LOG_LIMIT:
                    log.write(line)
                    log.flush()
                    written += len(line)
                    if written >= LOG_LIMIT:
                        log.write("\n[Velmo] The log reached 5 MB; further output is not kept.\n")
            now = time.monotonic()
            if not done and now - started > timeout:
                reason = f"Stopped after the {timeout}s time limit"
                break
            if not done and now - last_check > 2:
                last_check = now
                try:
                    run.progress(min(0.95, (now - started) / timeout), f"Running ({int(now - started)}s)")
                except Cancelled:
                    reason = "cancelled"
                    break
        if reason:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            log.write(f"\n[Velmo] {reason}.\n")
        proc.wait()
    if reason == "cancelled":
        raise Cancelled
    if reason:
        raise TimeoutError(f"{reason}. Raise the limit in the script settings if it needs longer.")
    code_ = proc.returncode
    duration = round(time.monotonic() - started, 2)
    files = sorted(p for p in outputs.rglob("*") if p.is_file())[:MAX_OUTPUT_FILES]
    run.artifact(log_path, ArtifactKind.log, "log", {"name": "run.log"})
    for f in files:
        run.artifact(f, ArtifactKind.report, f.suffix.lstrip(".").lower() or "file", {"name": f.relative_to(outputs).as_posix()})
    if code_ != 0:
        why = "killed for using more than its memory limit" if code_ in (-9, 137) or "MemoryError" in "".join(tail) else f"exit code {code_}"
        if code_ in (-24, -signal.SIGXCPU):
            why = "stopped at its CPU-time limit"
        raise RuntimeError(f"The script failed ({why}).\n\n" + "".join(tail[-25:]).strip())
    run.complete({"exit_code": 0, "duration_s": duration, **{f"last_{k}": v for k, v in list(metrics_seen.items())[:20]}},
                 {"outputs": [f.relative_to(outputs).as_posix() for f in files], "environment": cfg.get("environment"),
                  "python": sys.version.split()[0]})


@celery_app.task(name="velmo.script", bind=True, acks_late=True)
def script_task(self, experiment_id: str) -> None:
    run_training(experiment_id, self.request.id or "", execute)


def read_log(path: Path, offset: int = 0, limit: int = 256 * 1024) -> tuple[str, int]:
    """Part of a run log from byte `offset`; returns (text, next offset). Used by the API to follow output."""
    if not path.exists():
        return "", offset
    with path.open("rb") as f:
        f.seek(offset)
        data = f.read(limit)
    return data.decode("utf-8", errors="replace"), offset + len(data)
