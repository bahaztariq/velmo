"""FastAPI application entry point."""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from kerniq_api import __version__, imports
from kerniq_api.config import get_settings
from kerniq_api.routers import (
    account,
    architectures,
    auth,
    batch,
    code,
    datasets,
    deployments,
    eda,
    experiments,
    finetune,
    health,
    hub,
    live,
    notes,
    notifications,
    pipelines,
    projects,
    system,
    users,
    workspaces,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        await imports.mark_interrupted()
    except Exception:
        logging.getLogger("kerniq").warning("Could not check for interrupted imports", exc_info=True)
    sched = asyncio.create_task(imports.scheduler())
    yield
    sched.cancel()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Kerniq Studio API",
        version=__version__,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    from kerniq_api import audit

    app.middleware("http")(audit.middleware)

    @app.middleware("http")
    async def remember_method(request, call_next):
        from kerniq_api.deps import request_method

        request_method.set(request.method)
        return await call_next(request)

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    for r in (health, auth, account, users, architectures, workspaces, projects, datasets, eda, pipelines, experiments, notifications, live,
              hub, system, finetune, code, deployments, notes, batch):
        app.include_router(r.router, prefix="/api")
    app.include_router(eda.images, prefix="/api")
    return app


app = create_app()
