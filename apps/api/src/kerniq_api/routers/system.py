"""Live hardware stats for the dashboard. Every number here is measured, never simulated."""

import json
import os
import platform
import time

import psutil
from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool
from redis.asyncio import Redis

from kerniq_api.config import get_settings
from kerniq_api.deps import CurrentUser
from kerniq_api.monitor import KEY as GPU_KEY

router = APIRouter(prefix="/system", tags=["system"])


def _host_stats() -> dict:
    vm = psutil.virtual_memory()
    data_dir = get_settings().data_dir
    disk = psutil.disk_usage(str(data_dir if data_dir.exists() else "/"))
    return {
        "cpu": {"percent": psutil.cpu_percent(interval=0.25),
                "per_core": psutil.cpu_percent(interval=None, percpu=True),
                "cores": os.cpu_count(), "load_avg": list(os.getloadavg())},
        "memory": {"total": vm.total, "used": vm.total - vm.available, "percent": vm.percent},
        "disk": {"path": str(data_dir), "total": disk.total, "used": disk.used,
                 "free": disk.free, "percent": disk.percent},
        "platform": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine()},
    }


async def _gpu_stats() -> dict:
    try:
        redis = Redis.from_url(get_settings().redis_url)
        raw = await redis.get(GPU_KEY)
        await redis.aclose()
    except Exception:  # noqa: BLE001
        return {"status": "unavailable", "gpus": [], "detail": "Redis unreachable"}
    if raw is None:
        return {"status": "no_monitor", "gpus": [],
                "detail": "GPU monitor isn't running (no NVIDIA GPU, or Container Toolkit missing)"}
    payload = json.loads(raw)
    if not payload.get("available"):
        return {"status": "no_gpu", "gpus": [], "detail": "nvidia-smi not available"}
    return {"status": "ok", "gpus": payload["gpus"], "age_s": round(time.time() - payload["ts"], 1)}


@router.get("/hardware")
async def hardware(_: CurrentUser) -> dict:
    stats = await run_in_threadpool(_host_stats)
    stats["gpu"] = await _gpu_stats()
    return stats


@router.get("/workers")
async def workers(_: CurrentUser) -> dict:
    """Which engine workers are online and how many jobs wait in each queue."""
    from kerniq_api import jobs

    try:
        online = await run_in_threadpool(jobs.active_workers)
        queued = await run_in_threadpool(jobs.queue_lengths)
        return {"reachable": True, "workers": online, "queued": queued}
    except Exception as exc:  # noqa: BLE001
        return {"reachable": False, "workers": {}, "queued": {}, "error": str(exc)[:300]}
