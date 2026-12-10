"""Hardware monitor service: samples GPUs and publishes to Redis.

Runs as its own container with GPU access (compose profile "gpu"), so the API
container stays free of NVIDIA dependencies. Usage: python -m kerniq_api.monitor
"""

import json
import logging
import time

from redis import Redis

from kerniq_api import gpu
from kerniq_api.config import get_settings

KEY = "kerniq:hardware:gpus"
INTERVAL_S = 2
TTL_S = 15

log = logging.getLogger("kerniq.monitor")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    redis = Redis.from_url(get_settings().redis_url)
    log.info("GPU monitor started")
    while True:
        try:
            gpus = gpu.sample()
            payload = {"ts": time.time(), "available": gpus is not None, "gpus": gpus or []}
            redis.set(KEY, json.dumps(payload), ex=TTL_S)
        except Exception:  # keep sampling; a transient nvidia-smi or Redis error shouldn't kill it
            log.exception("GPU sample failed")
        time.sleep(INTERVAL_S)


if __name__ == "__main__":
    main()
