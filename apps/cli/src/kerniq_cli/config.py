"""Read and write ~/.kerniq/config/kerniq.env (simple KEY=VALUE file)."""

import secrets
from pathlib import Path

DEFAULTS = {
    "KERNIQ_PORT": "8988",
    "KERNIQ_BIND": "127.0.0.1",
    "KERNIQ_VERSION": "dev",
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
    body = "# Kerniq configuration. Managed by the kerniq CLI.\n"
    body += "".join(f"{k}={v}\n" for k, v in sorted(values.items()))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(body)
    tmp.chmod(0o600)
    tmp.replace(path)


def init(path: Path, home: Path) -> tuple[dict[str, str], bool]:
    """Load config, filling in any missing keys. Never overwrites existing values.

    Returns (config, changed).
    """
    values = load(path)
    before = dict(values)
    values.setdefault("KERNIQ_HOME", str(home))
    for k, v in DEFAULTS.items():
        values.setdefault(k, v)
    values.setdefault("KERNIQ_DB_PASSWORD", secrets.token_urlsafe(24))
    values.setdefault("KERNIQ_SECRET_KEY", secrets.token_urlsafe(48))
    return values, values != before


class ConfigError(ValueError):
    pass


def validate(values: dict[str, str]) -> None:
    try:
        port = int(values["KERNIQ_PORT"])
    except (KeyError, ValueError):
        raise ConfigError("KERNIQ_PORT must be a number") from None
    if not 1 <= port <= 65535:
        raise ConfigError(f"KERNIQ_PORT {port} is out of range (1-65535)")
    for key in ("KERNIQ_DB_PASSWORD", "KERNIQ_SECRET_KEY"):
        if len(values.get(key, "")) < 16:
            raise ConfigError(f"{key} is missing or too short")
