"""Celery job queue shared by the API (which only enqueues) and the workers.

The API never imports ML libraries: it sends tasks by name. Each engine
(classic ML, PyTorch, TensorFlow, fine-tuning, custom Python) runs in its own
worker image and listens on its own queue.
"""

import os

from celery import Celery

from kerniq_api.config import get_settings
from kerniq_api.models import Framework

QUEUE = {
    Framework.sklearn: "classic",
    Framework.pytorch: "torch",
    Framework.keras: "tensorflow",
    Framework.finetune: "finetune",
    Framework.python: "classic",
}
# Code Studio environments: each is an engine image, so a script gets that engine's libraries.
ENVIRONMENTS = {
    "classic": ("classic", "Classic ML: pandas, NumPy, scikit-learn, XGBoost, LightGBM, CatBoost, matplotlib, seaborn"),
    "torch": ("torch", "PyTorch and torchvision, plus pandas and NumPy"),
    "tensorflow": ("tensorflow", "TensorFlow and Keras, plus pandas and NumPy"),
    "finetune": ("finetune", "Transformers, PEFT, TRL, datasets and PyTorch"),
}

celery_app = Celery("kerniq", broker=get_settings().redis_url, backend=get_settings().redis_url)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_acks_late=True,  # a job survives a worker restart instead of being lost
    worker_prefetch_multiplier=1,  # one heavy job at a time per worker process
    task_track_started=True,
    broker_connection_retry_on_startup=True,
    result_expires=3600,
    # GPU workers set this to 1 so each run starts in a fresh process and GPU placement always applies.
    worker_max_tasks_per_child=int(os.environ.get("KERNIQ_MAX_TASKS_PER_CHILD", "0")) or None,
)


def enqueue_training(experiment_id: str, framework: Framework, environment: str | None = None) -> str:
    if framework == Framework.python:  # Code Studio scripts run on the engine worker of their environment
        result = celery_app.send_task("kerniq.script", args=[experiment_id], queue=ENVIRONMENTS[environment or "classic"][0])
    else:
        result = celery_app.send_task("kerniq.train", args=[experiment_id], queue=QUEUE[framework])
    return result.id


def cancel(task_id: str) -> None:
    if task_id:
        celery_app.control.revoke(task_id, terminate=True, signal="SIGTERM")


def run_sync(name: str, args: list, queue: str, timeout: float = 90):
    """Run a short task on a worker and wait for its result (pipeline previews, prediction tests)."""
    return celery_app.send_task(name, args=args, queue=queue).get(timeout=timeout)


def queue_lengths() -> dict[str, int]:
    from redis import Redis

    r = Redis.from_url(get_settings().redis_url)
    return {q: r.llen(q) for q in set(QUEUE.values())}


def active_workers() -> dict[str, list[str]]:
    """Which workers are online and which queues they serve (empty if none respond)."""
    replies = celery_app.control.inspect(timeout=1.0).active_queues() or {}
    return {worker: [q["name"] for q in queues] for worker, queues in replies.items()}
