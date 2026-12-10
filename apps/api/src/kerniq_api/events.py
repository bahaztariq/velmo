"""Live events over Redis pub/sub: workers publish, the API's WebSockets forward.

Events are best effort. The database is the source of truth, so a Redis hiccup never
fails a training run; the dashboard catches up from the database on its next poll.
"""

import json
import logging
from functools import lru_cache

from kerniq_api.config import get_settings

log = logging.getLogger(__name__)


def experiment_channel(experiment_id) -> str:
    return f"kerniq:experiment:{experiment_id}"


def project_channel(project_id) -> str:
    return f"kerniq:project:{project_id}"


@lru_cache
def _client():
    from redis import Redis

    return Redis.from_url(get_settings().redis_url, socket_connect_timeout=2, socket_timeout=2)


def publish(project_id, experiment_id, event: dict) -> None:
    """Synchronous publish, for workers."""
    data = json.dumps(event, default=str)
    try:
        r = _client()
        r.publish(experiment_channel(experiment_id), data)
        r.publish(project_channel(project_id), data)
    except Exception as exc:  # noqa: BLE001
        log.debug("event publish skipped: %s", exc)
