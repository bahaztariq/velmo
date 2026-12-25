"""Cancelling must free the worker, even in the middle of a library call that Python can't interrupt."""

import multiprocessing
import signal
import time
import uuid

from conftest import make_dataset, make_experiment
from velmo_api import runtime
from velmo_api.models import Experiment, RunStatus
from velmo_api.runtime import run_training, session


def _stuck_worker(experiment_id):
    runtime.CANCEL_POLL_S = runtime.CANCEL_GRACE_S = 0.2
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # like a long C call: the signal has no effect
    run_training(experiment_id, "task", lambda run: (run.running(), time.sleep(60)))


def _status(experiment_id, value=None):
    with session() as s:
        exp = s.query(Experiment).filter(Experiment.id == uuid.UUID(experiment_id)).one()
        if value:
            exp.status = value
            s.commit()
        return exp.status


def test_every_copy_of_a_cancelled_job_ends(project, churn):
    exp_id = make_experiment(project, make_dataset(project, churn), "classification", "decision_tree", target="churn")
    ctx = multiprocessing.get_context("spawn")
    copies = [ctx.Process(target=_stuck_worker, args=(exp_id,)) for _ in range(2)]
    for p in copies:
        p.start()
    deadline = time.monotonic() + 60
    while _status(exp_id) != RunStatus.running and time.monotonic() < deadline:
        time.sleep(0.1)
    time.sleep(2)
    assert all(p.is_alive() for p in copies)
    _status(exp_id, RunStatus.cancelled)
    for p in copies:
        p.join(15)
    assert [p.exitcode for p in copies] == [-signal.SIGKILL] * 2
    assert _status(exp_id) == RunStatus.cancelled


def test_the_stop_signal_of_a_cancel_is_not_a_failure(project, churn):
    exp_id = make_experiment(project, make_dataset(project, churn), "classification", "decision_tree", target="churn")

    def train(run):
        _status(exp_id, RunStatus.cancelled)
        raise SystemExit

    try:
        run_training(exp_id, "", train)
    except SystemExit:
        pass
    assert _status(exp_id) == RunStatus.cancelled
