"""Long jobs must be delivered once, and jobs of a dead worker must still be handed on. Needs a redis-server binary."""

import shutil
import socket
import subprocess
import time

import pytest
from kombu import Connection
from kombu.transport import redis as redis_transport

from kerniq_api.jobs import KeepAliveQoS

pytestmark = pytest.mark.skipif(not shutil.which("redis-server"), reason="redis-server isn't installed")
TIMEOUT = 2


@pytest.fixture
def broker(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--dir", str(tmp_path)], stdout=subprocess.DEVNULL)
    url = f"redis://127.0.0.1:{port}/0"
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), 0.1).close()
            break
        except OSError:
            time.sleep(0.1)
    conns = []

    def worker():
        c = Connection(url, transport_options={"visibility_timeout": TIMEOUT})
        conns.append(c)
        return c.SimpleQueue("classic")

    yield worker
    for c in conns:
        c.release()
    proc.kill()
    proc.wait()


def sweep(queue):
    """What a worker's event loop does every few seconds."""
    queue.channel.qos.restore_visible(num=10, interval=1)


def sweep_elsewhere(queue):
    """The same from another machine: it looks for expired jobs, but can't renew the ones this process holds."""
    redis_transport.QoS.restore_visible(queue.channel.qos, num=10, interval=1)


def waiting(queue) -> int:
    with queue.channel.conn_or_acquire() as client:
        return client.llen("classic")


def test_running_job_is_not_delivered_twice(broker):
    busy, idle = broker(), broker()
    busy.put({"job": 1})
    message = busy.get(timeout=2)
    for _ in range(8):  # twice the visibility timeout
        time.sleep(TIMEOUT / 4)
        sweep(busy)
        sweep_elsewhere(idle)
    assert waiting(idle) == 0
    message.ack()
    time.sleep(TIMEOUT + 0.5)
    sweep(busy)
    sweep_elsewhere(idle)
    assert waiting(idle) == 0


def test_job_survives_the_computer_sleeping(broker):
    busy = broker()
    busy.put({"job": 1})
    busy.get(timeout=2)
    time.sleep(TIMEOUT + 0.5)  # no sweep ran meanwhile
    sweep(busy)
    assert waiting(busy) == 0


def test_job_of_a_dead_worker_is_handed_on(broker):
    dead, idle = broker(), broker()
    dead.put({"job": 1})
    dead.get(timeout=2)
    KeepAliveQoS._all.discard(dead.channel.qos)  # its process is gone, so nothing renews the job
    time.sleep(TIMEOUT + 0.5)
    sweep_elsewhere(idle)
    assert idle.get(timeout=2).payload == {"job": 1}
