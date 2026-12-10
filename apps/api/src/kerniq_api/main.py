"""FastAPI application entry point."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from kerniq_api import __version__
from kerniq_api.config import get_settings
from kerniq_api.routers import (
    auth,
    datasets,
    health,
    projects,
    system,
    users,
    workspaces,
)


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Kerniq Studio API",
        version=__version__,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    for r in (health, auth, users, workspaces, projects, datasets, system):
        app.include_router(r.router, prefix="/api")
    return app


app = create_app()
