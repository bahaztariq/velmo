"""Encrypts connection secrets (database URLs, storage keys) before they are stored.

The key comes from VELMO_SECRET_KEY, so a copy of the database alone does not reveal them.
Changing the secret key makes stored secrets unreadable; scheduled imports then ask for them again."""

import base64
import hashlib

from cryptography.fernet import Fernet, InvalidToken

from velmo_api.config import get_settings


def _box() -> Fernet:
    # "kerniq" is the project's old name. Changing it here would make every saved secret unreadable.
    key = hashlib.sha256(("kerniq-secrets:" + get_settings().secret_key).encode()).digest()
    return Fernet(base64.urlsafe_b64encode(key))


def seal(value: str) -> str:
    return _box().encrypt(value.encode()).decode()


def open_(token: str) -> str:
    try:
        return _box().decrypt(token.encode()).decode()
    except InvalidToken:
        raise ValueError("A saved password can't be read (the server's secret key changed). Enter it again.") from None
