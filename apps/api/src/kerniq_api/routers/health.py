"""Liveness and readiness probes used by Docker health checks and `kerniq status`."""

from fastapi import APIRouter, Response, status
from redis.asyncio import Redis
from sqlalchemy import text

from kerniq_api import __version__
from kerniq_api.config import get_settings
from kerniq_api.db import engine

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict:
    """Liveness: the process is up and serving requests."""
    return {"status": "ok", "version": __version__}


@router.get("/ready")
async def ready(response: Response) -> dict:
    """Readiness: the API can reach PostgreSQL and Redis."""
    checks: dict[str, str] = {}
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:  # noqa: BLE001 - report any failure as not ready
        checks["database"] = f"error: {type(exc).__name__}"
    try:
        redis = Redis.from_url(get_settings().redis_url)
        await redis.ping()
        await redis.aclose()
        checks["redis"] = "ok"
    except Exception as exc:  # noqa: BLE001
        checks["redis"] = f"error: {type(exc).__name__}"

    ok = all(v == "ok" for v in checks.values())
    if not ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "ok" if ok else "degraded", "checks": checks}
