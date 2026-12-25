"""Read and write ~/.velmo/config/velmo.env (simple KEY=VALUE file)."""

import secrets
from pathlib import Path

DEFAULTS = {
    "VELMO_PORT": "8988",
    "VELMO_BIND": "127.0.0.1",
    "VELMO_VERSION": "dev",
}


def load(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def save(path: Path, values: dict[str, str]) -> None:
    """Write config atomically with owner-only permissions (it holds secrets)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "# Velmo configuration. Managed by the velmo CLI.\n"
    body += "".join(f"{k}={v}\n" for k, v in sorted(values.items()))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(body)
    tmp.chmod(0o600)
    tmp.replace(path)


def migrate(path: Path) -> bool:
    """Carry the settings of an install from before the rename (kerniq.env) over to velmo.env.

    The database password and secret key must survive, or the data can't be opened. The old file
    stays, so going back to the previous version still works. Returns True if it did anything.
    """
    old = path.with_name("kerniq.env")
    if path.exists() or not old.exists():
        return False
    save(path, {f"VELMO_{k.removeprefix('KERNIQ_')}" if k.startswith("KERNIQ_") else k: v for k, v in load(old).items()})
    return True


def init(path: Path, home: Path) -> tuple[dict[str, str], bool]:
    """Load config, filling in any missing keys. Never overwrites existing values.

    Returns (config, changed).
    """
    values = load(path)
    before = dict(values)
    values.setdefault("VELMO_HOME", str(home))
    for k, v in DEFAULTS.items():
        values.setdefault(k, v)
    values.setdefault("VELMO_DB_PASSWORD", secrets.token_urlsafe(24))
    values.setdefault("VELMO_SECRET_KEY", secrets.token_urlsafe(48))
    return values, values != before


class ConfigError(ValueError):
    pass


def validate(values: dict[str, str]) -> None:
    try:
        port = int(values["VELMO_PORT"])
    except (KeyError, ValueError):
        raise ConfigError("VELMO_PORT must be a number") from None
    if not 1 <= port <= 65535:
        raise ConfigError(f"VELMO_PORT {port} is out of range (1-65535)")
    for key in ("VELMO_DB_PASSWORD", "VELMO_SECRET_KEY"):
        if len(values.get(key, "")) < 16:
            raise ConfigError(f"{key} is missing or too short")
