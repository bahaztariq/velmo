"""Runtime settings, read from environment variables (prefix VELMO_)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VELMO_", env_file=".env", extra="ignore")

    env: str = "production"
    version: str = "dev"  # the image tag, used in generated deployment bundles
    database_url: str = "postgresql+asyncpg://kerniq:kerniq@localhost:5432/kerniq"
    redis_url: str = "redis://localhost:6379/0"
    # Inside the containers. The database stores full file paths under it, so it keeps the project's old name.
    data_dir: Path = Path("/var/lib/kerniq")
    host_home: str = "~/.velmo"  # the same folder as people see it on the server, for hints in the UI
    secret_key: str = "change-me"
    cors_origins: list[str] = []
    session_days: int = 14
    # After the first (admin) account exists, only admins can add users unless this is on.
    allow_signup: bool = False
    max_upload_gb: float = 50
    # Optional. Public Hugging Face and Kaggle content works without these;
    # they only unlock gated/private repos and full Kaggle search.
    hf_token: str = ""
    kaggle_username: str = ""
    kaggle_key: str = ""
    # Optional. With an SMTP server, "Forgot password" emails a reset link; without one, an admin
    # makes the link in Settings (or with "velmo reset-password") and passes it on.
    smtp_url: str = ""  # smtp://user:password@host:587 (STARTTLS) or smtps://...:465
    mail_from: str = ""
    public_url: str = ""  # how people reach Velmo, for links in emails, e.g. https://velmo.example.com


@lru_cache
def get_settings() -> Settings:
    return Settings()
