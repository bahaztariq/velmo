"""Celery job queue shared by the API (which only enqueues) and the workers.

The API never imports ML libraries: it sends tasks by name. Each engine
(classic ML, PyTorch, TensorFlow, fine-tuning, custom Python) runs in its own
worker image and listens on its own queue.
"""

import os
from time import time
from typing import ClassVar
from weakref import WeakSet

from celery import Celery
from celery.exceptions import TimeoutError as CeleryTimeout
from celery.signals import worker_init
from kombu.transport import redis as redis_transport

from velmo_api.config import get_settings
from velmo_api.models import Framework

QUEUE = {
    Framework.sklearn: "classic",
    Framework.pytorch: "torch",
    Framework.keras: "tensorflow",
    Framework.finetune: "finetune",
    Framework.python: "classic",
}
# Short classic ML jobs that someone is waiting for (previews, exports, predictions). They have their own
# worker: on the training queue they would wait until a training run, which can take hours, is done.
QUICK = "classic-quick"
# Code Studio environments: each is an engine image, so a script gets that engine's libraries.
ENVIRONMENTS = {
    "classic": ("classic", "Classic ML: pandas, NumPy, scikit-learn, XGBoost, LightGBM, CatBoost, matplotlib, seaborn"),
    "torch": ("torch", "PyTorch and torchvision, plus pandas and NumPy"),
    "tensorflow": ("tensorflow", "TensorFlow and Keras, plus pandas and NumPy"),
    "finetune": ("finetune", "Transformers, PEFT, TRL, datasets and PyTorch"),
}


class KeepAliveQoS(redis_transport.QoS):
    """Keeps a job that is still being worked on from being handed out again.

    Redis has no idea whether a worker is alive, so Celery redelivers any unfinished job after the
    visibility timeout (an hour), even while it is running. Here each worker renews the timestamp of
    the jobs it holds, every time it is about to look for expired ones (about every 10 seconds, in the
    worker's main process). A job is then redelivered only when its worker stopped renewing it.
    """

    _all: ClassVar[WeakSet] = WeakSet()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._all.add(self)

    def renew(self) -> None:
        held = [tag for tag in list(self._delivered or ()) if tag not in self._dirty]
        if held:
            with self.channel.conn_or_acquire() as client:  # xx: never bring back a job that was just acknowledged
                client.zadd(self.unacked_index_key, dict.fromkeys(held, time()), xx=True)

    def restore_visible(self, *args, **kwargs):
        # The channel that looks for expired jobs isn't always the one that holds them.
        for qos in list(self._all):
            if qos.channel.connection is not None:  # closed channels hold nothing
                qos.renew()
        return super().restore_visible(*args, **kwargs)


redis_transport.Channel.QoS = KeepAliveQoS

celery_app = Celery("velmo", broker=get_settings().redis_url, backend=get_settings().redis_url)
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
    worker_max_tasks_per_child=int(os.environ.get("VELMO_MAX_TASKS_PER_CHILD", "0")) or None,
)


@worker_init.connect
def accept_legacy_names(sender=None, **_) -> None:
    """Also run jobs that were queued as kerniq.* before the rename; Redis keeps them across an update."""
    tasks = celery_app.tasks
    for name in [n for n in tasks if n.startswith("velmo.")]:
        tasks["kerniq." + name.removeprefix("velmo.")] = tasks[name]


def enqueue_training(experiment_id: str, framework: Framework, environment: str | None = None) -> str:
    if framework == Framework.python:  # Code Studio scripts run on the engine worker of their environment
        result = celery_app.send_task("velmo.script", args=[experiment_id], queue=ENVIRONMENTS[environment or "classic"][0])
    else:
        result = celery_app.send_task("velmo.train", args=[experiment_id], queue=QUEUE[framework])
    return result.id


def cancel(task_id: str) -> None:
    if task_id:
        celery_app.control.revoke(task_id, terminate=True, signal="SIGTERM")


def run_sync(name: str, args: list, queue: str, timeout: float = 90):
    """Run a short task on a worker and wait for its result (pipeline previews, prediction tests)."""
    # expires: once nobody is waiting any more, a worker that gets to the task late skips it
    result = celery_app.send_task(name, args=args, queue=queue, expires=timeout)
    try:
        return result.get(timeout=timeout)
    except CeleryTimeout:  # not a subclass of the built-in TimeoutError, which callers catch
        raise TimeoutError(f"No {queue} worker finished this in {timeout:.0f} seconds") from None


def queue_lengths() -> dict[str, int]:
    from redis import Redis

    r = Redis.from_url(get_settings().redis_url)
    return {q: r.llen(q) for q in {*QUEUE.values(), QUICK}}


def active_workers() -> dict[str, list[str]]:
    """Which workers are online and which queues they serve (empty if none respond)."""
    replies = celery_app.control.inspect(timeout=1.0).active_queues() or {}
    return {worker: [q["name"] for q in queues] for worker, queues in replies.items()}
