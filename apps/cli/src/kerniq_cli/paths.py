"""Filesystem layout of a Kerniq installation.

KERNIQ_HOME (default ~/.kerniq) holds config, data, models and logs.
KERNIQ_APP_DIR (default $KERNIQ_HOME/app) holds the application files
(docker-compose.yml and service sources) installed by install.sh.
"""

import os
from pathlib import Path

DATA_SUBDIRS = (
    "config",
    "data/datasets",
    "data/projects",
    "data/experiments",
    "models",
    "artifacts",
    "checkpoints",
    "cache",
    "logs",
    "backups",
)


def kerniq_home() -> Path:
    return Path(os.environ.get("KERNIQ_HOME", "~/.kerniq")).expanduser()


def app_dir() -> Path:
    return Path(os.environ.get("KERNIQ_APP_DIR", kerniq_home() / "app")).expanduser()


def config_file() -> Path:
    return kerniq_home() / "config" / "kerniq.env"


def compose_file() -> Path:
    return app_dir() / "docker-compose.yml"


def ensure_layout(home: Path | None = None) -> list[Path]:
    """Create missing data directories. Returns the ones that were created."""
    home = home or kerniq_home()
    created = []
    for sub in DATA_SUBDIRS:
        p = home / sub
        if not p.exists():
            p.mkdir(parents=True)
            created.append(p)
    return created
