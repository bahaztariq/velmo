<p align="center">
  <img src="docs/brand/kerniq-mark.svg" alt="Kerniq" width="96">
</p>

<h1 align="center">Kerniq</h1>

<p align="center">Your self-hosted workspace for Machine Learning and Deep Learning.</p>

<!-- Dashboard preview: added once the dashboard UI lands (Phase 1, step 4). -->

Kerniq runs on your own Linux server or GPU box. The browser is the management
interface; all datasets, models and computation stay on your infrastructure.

> **Status:** Phase 1 (foundation and CLI) in progress. Only what is listed under
> "Implemented" below actually works today.

## Implemented

- Monorepo skeleton (`apps/api`, `apps/frontend`, `infrastructure/`)
- FastAPI API with `/api/health` and `/api/ready` (checks PostgreSQL and Redis)
- Alembic migrations, run automatically when the API container starts
- Docker Compose stack: PostgreSQL, Redis, API, frontend (nginx)
  - Only the dashboard port is published, on `127.0.0.1` by default
  - Health checks, restart policies, persistent data under `~/.kerniq/`

- `install.sh`: checks distro, architecture, RAM, disk, Docker, Compose, NVIDIA
  driver and Container Toolkit; supports `--dry-run`; never overwrites config;
  keeps the previous version in `~/.kerniq/backups/` for rollback
- `kerniq` CLI: `launch studio [-p PORT] [--host ADDR]`, `stop studio`,
  `restart studio`, `status`, `doctor`, `logs [-f]`, `update`, `uninstall [--purge]`

## Planned (Phase 1)

- User auth, workspaces, projects, dataset upload, hardware stats
- Dashboard UI

## Install

```bash
curl -fsSL https://kerniq.ai/install.sh | bash      # or: bash install.sh --dry-run
kerniq launch studio --port 8988
```

While the repository is private, install from a local checkout instead:

```bash
git clone https://github.com/bahaztariq/kerniq && cd kerniq
KERNIQ_SOURCE_DIR=$PWD bash install.sh
```

## Development

```bash
# API
cd apps/api && uv sync && uv run pytest
uv run uvicorn kerniq_api.main:app --reload    # http://localhost:8000/api/docs

# Frontend
cd apps/frontend && npm install && npm run dev  # http://localhost:5173

# Full stack
cp .env.example .env    # set KERNIQ_DB_PASSWORD and KERNIQ_SECRET_KEY
docker compose --env-file .env up -d --build --wait
open http://localhost:8988
```

## Layout

```
apps/api/          FastAPI server (lightweight, no ML dependencies)
apps/frontend/     React + TypeScript + Vite dashboard
apps/cli/          kerniq command-line tool (Typer + Rich)
install.sh         One-line installer
infrastructure/    Dockerfiles and scripts
docker-compose.yml Service definitions used by the CLI
```
