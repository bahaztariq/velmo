"""Filesystem layout of a Velmo installation.

VELMO_HOME (default ~/.velmo) holds config, data, models and logs. An install made when
Velmo was called Kerniq stays in ~/.kerniq: moving a live database is a risk for no gain.
VELMO_APP_DIR (default $VELMO_HOME/app) holds the application files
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


def velmo_home() -> Path:
    env = os.environ.get("VELMO_HOME") or os.environ.get("KERNIQ_HOME")
    if env:
        return Path(env).expanduser()
    new, old = Path("~/.velmo").expanduser(), Path("~/.kerniq").expanduser()
    return old if _configured(old) and not _configured(new) else new


def _configured(home: Path) -> bool:
    return any((home / "config" / name).exists() for name in ("velmo.env", "kerniq.env"))


def app_dir() -> Path:
    return Path(os.environ.get("VELMO_APP_DIR") or os.environ.get("KERNIQ_APP_DIR") or velmo_home() / "app").expanduser()


def config_file() -> Path:
    return velmo_home() / "config" / "velmo.env"


def compose_file() -> Path:
    return app_dir() / "docker-compose.yml"


def ensure_layout(home: Path | None = None) -> list[Path]:
    """Create missing data directories. Returns the ones that were created."""
    home = home or velmo_home()
    created = []
    for sub in DATA_SUBDIRS:
        p = home / sub
        if not p.exists():
            p.mkdir(parents=True)
            created.append(p)
    return created
