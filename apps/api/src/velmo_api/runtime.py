"""Helpers for training workers: record status, metrics, artifacts, and stream them live.

Workers use a synchronous database connection (psycopg) and write the same tables the
API reads, so a job's progress survives page reloads and API restarts.
"""

import os
import platform
import shutil
import signal
import socket
import threading
import traceback
import uuid
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from velmo_api import events
from velmo_api.config import get_settings
from velmo_api.models import (
    Artifact,
    ArtifactKind,
    Dataset,
    DatasetVersion,
    Experiment,
    ExperimentMetric,
    Notification,
    RunStatus,
)


class Cancelled(Exception):
    pass


class Paused(Exception):
    """Raised between steps when the user pauses a run; engines with checkpoints can resume it."""


@lru_cache
def _maker() -> sessionmaker:
    url = get_settings().database_url.replace("+asyncpg", "+psycopg").replace("+aiosqlite", "")
    return sessionmaker(create_engine(url, pool_pre_ping=True), expire_on_commit=False)


@contextmanager
def session() -> Session:
    s = _maker()()
    try:
        yield s
    finally:
        s.close()


def experiment_dir(exp: Experiment) -> Path:
    d = get_settings().data_dir / "artifacts" / "experiments" / str(exp.project_id) / str(exp.id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def checkpoint_dir(exp: Experiment) -> Path:
    d = get_settings().data_dir / "artifacts" / "checkpoints" / str(exp.id)
    d.mkdir(parents=True, exist_ok=True)
    return d


def hardware_info() -> dict:
    info = {"host": socket.gethostname(), "python": platform.python_version(), "cpus": os.cpu_count(),
            "platform": platform.platform()}
    with suppress(ImportError):
        import psutil

        info["ram_bytes"] = psutil.virtual_memory().total
    if shutil.which("nvidia-smi"):
        from velmo_api import gpu

        with suppress(Exception):  # GPU details are informational only
            info["gpus"] = [{"name": g["name"], "memory_total_mb": g["memory_total_mb"]} for g in gpu.sample() or []]
    return info


class Run:
    """Handle for one experiment inside a worker."""

    def __init__(self, experiment_id: str, task_id: str = ""):
        self.id = uuid.UUID(experiment_id)
        self.task_id = task_id
        with session() as s:
            exp = s.get(Experiment, self.id)
            if exp is None:
                raise LookupError(f"experiment {experiment_id} not found")
            self.project_id = exp.project_id
            self.config = dict(exp.config or {})
            self.exp = exp

    # ---- state
    def _update(self, **values) -> None:
        with session() as s:
            exp = s.get(Experiment, self.id)
            for k, v in values.items():
                setattr(exp, k, v)
            s.commit()
        events.publish(self.project_id, self.id, {"type": "status", "experiment_id": str(self.id),
                                                  **{k: v for k, v in values.items() if k != "results"}})

    def _status(self) -> RunStatus | None:
        with session() as s:
            return s.scalar(select(Experiment.status).where(Experiment.id == self.id))

    def check_cancelled(self) -> None:
        status = self._status()
        if status == RunStatus.cancelled:
            raise Cancelled
        if status == RunStatus.paused:
            raise Paused

    def preparing(self, message: str = "Preparing") -> None:
        self._update(status=RunStatus.preparing, message=message, worker=socket.gethostname(),
                     task_id=self.task_id, hardware=hardware_info())

    def running(self, message: str = "Training") -> None:
        self._update(status=RunStatus.running, message=message, started_at=datetime.now(UTC))

    def progress(self, fraction: float, message: str | None = None) -> None:
        self.check_cancelled()
        values = {"progress": round(max(0.0, min(1.0, fraction)), 4)}
        if message:
            values["message"] = message
        self._update(**values)

    def log(self, name: str, step: int, value: float) -> None:
        with session() as s:
            s.add(ExperimentMetric(experiment_id=self.id, name=name, step=step, value=float(value)))
            s.commit()
        events.publish(self.project_id, self.id, {"type": "metric", "experiment_id": str(self.id),
                                                  "name": name, "step": step, "value": float(value)})

    def log_many(self, step: int, values: dict[str, float]) -> None:
        with session() as s:
            for k, v in values.items():
                s.add(ExperimentMetric(experiment_id=self.id, name=k, step=step, value=float(v)))
            s.commit()
        for k, v in values.items():
            events.publish(self.project_id, self.id, {"type": "metric", "experiment_id": str(self.id),
                                                      "name": k, "step": step, "value": float(v)})

    def artifact(self, path: Path, kind: ArtifactKind, fmt: str, meta: dict | None = None) -> None:
        size = path.stat().st_size if path.is_file() else sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
        with session() as s:
            s.add(Artifact(experiment_id=self.id, kind=kind, format=fmt, path=str(path), size_bytes=size,
                           meta=meta or {}))
            s.commit()

    def complete(self, metrics: dict, results: dict | None = None) -> None:
        self._update(status=RunStatus.completed, progress=1.0, message="Completed", metrics=metrics,
                     results=results or {}, finished_at=datetime.now(UTC))
        self._notify("completed")

    def fail(self, exc: BaseException) -> None:
        if not isinstance(exc, (Cancelled, Paused)) and self._status() == RunStatus.cancelled:
            exc = Cancelled()  # stopped by the signal that cancelling sends, not by a fault
        if isinstance(exc, Cancelled):
            self._update(message="Cancelled", finished_at=datetime.now(UTC))
            return
        if isinstance(exc, Paused):
            self._update(message="Paused. Resume continues from the last saved epoch.")
            return
        detail = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        self._update(status=RunStatus.failed, message="Failed", error=detail[:4000],
                     finished_at=datetime.now(UTC))
        self._notify("failed")

    def _notify(self, outcome: str) -> None:
        with session() as s:
            exp = s.get(Experiment, self.id)
            s.add(Notification(user_id=exp.created_by, kind=f"experiment_{outcome}",
                               title=f"{exp.name} {outcome}", link=f"/experiments/{exp.id}"))
            s.commit()

    # ---- inputs
    def dataset_path(self) -> tuple[Path, str]:
        with session() as s:
            exp = s.get(Experiment, self.id)
            ds = s.get(Dataset, exp.dataset_id) if exp.dataset_id else None
            if ds is None:
                raise ValueError("The experiment's dataset was deleted")
            v = s.scalar(select(DatasetVersion).where(DatasetVersion.dataset_id == ds.id,
                                                      DatasetVersion.version == exp.dataset_version))
            if v is None:
                raise ValueError(f"Dataset version {exp.dataset_version} no longer exists")
            return Path(v.storage_path), ds.format.value


CANCEL_POLL_S = 3.0
CANCEL_GRACE_S = 10.0


@contextmanager
def stop_when_cancelled(run: Run):
    """End this worker process if its run is cancelled and doesn't stop by itself.

    A run notices a cancel between steps, but one step can be a single library call of many minutes, and
    Python handles the SIGTERM that Celery sends only once that call returns. Celery also signals just one
    process per job, so a second copy of the job would carry on. Every copy therefore watches for itself.
    The pool replaces the process, and the job isn't queued again.
    """
    done = threading.Event()

    def watch() -> None:
        while not done.wait(CANCEL_POLL_S):
            with suppress(Exception):  # the database may be briefly unreachable; look again next time
                if run._status() == RunStatus.cancelled:
                    if not done.wait(CANCEL_GRACE_S):
                        os.kill(os.getpid(), signal.SIGKILL)
                    return

    if run.task_id:  # only inside a worker, where the process is ours to end
        threading.Thread(target=watch, name="cancel-watch", daemon=True).start()
    try:
        yield
    finally:
        done.set()


def run_training(experiment_id: str, task_id: str, train_fn) -> None:
    """Common wrapper: lifecycle, error capture. train_fn(run) does the actual work."""
    run = Run(experiment_id, task_id)
    if run.exp.status in (RunStatus.completed, RunStatus.failed):
        return  # a leftover copy of a job that already ended; running it would overwrite the results
    try:
        run.check_cancelled()
        run.preparing()
        from velmo_api import scheduling

        placed = scheduling.place(run)
        run._update(hardware={**hardware_info(), "placement": placed}, message="Preparing")
        with stop_when_cancelled(run):
            train_fn(run)
    except BaseException as exc:
        run.fail(exc)
        if not isinstance(exc, (Exception, Cancelled, Paused)):
            raise
