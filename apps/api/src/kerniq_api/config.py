"""Runtime settings, read from environment variables (prefix KERNIQ_)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KERNIQ_", env_file=".env", extra="ignore")

    env: str = "production"
    version: str = "dev"  # the image tag, used in generated deployment bundles
    database_url: str = "postgresql+asyncpg://kerniq:kerniq@localhost:5432/kerniq"
    redis_url: str = "redis://localhost:6379/0"
    data_dir: Path = Path("/var/lib/kerniq")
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
    # makes the link in Settings (or with "kerniq reset-password") and passes it on.
    smtp_url: str = ""  # smtp://user:password@host:587 (STARTTLS) or smtps://...:465
    mail_from: str = ""
    public_url: str = ""  # how people reach KERNIQ, for links in emails, e.g. https://kerniq.example.com


@lru_cache
def get_settings() -> Settings:
    return Settings()
