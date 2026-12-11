"""Password hashing and session tokens."""

import hashlib
import secrets

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError

_hasher = PasswordHasher()
# A real hash to verify against when the user doesn't exist, so login timing
# doesn't reveal which emails have accounts.
_DUMMY_HASH = _hasher.hash("kerniq-dummy-password")


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str | None) -> bool:
    try:
        return _hasher.verify(password_hash or _DUMMY_HASH, password) and password_hash is not None
    except (VerifyMismatchError, InvalidHashError):
        return False


def new_session_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# ---------------------------------------------------------------- API tokens

TOKEN_PREFIX = "kq_"


def new_api_token() -> str:
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


# ---------------------------------------------------------------- two-factor (TOTP, RFC 6238)

def new_totp_secret() -> str:
    import base64

    return base64.b32encode(secrets.token_bytes(20)).decode().rstrip("=")


def totp_code(secret: str, step: int, digits: int = 6) -> str:
    import base64
    import hmac
    import struct

    key = base64.b32decode(secret + "=" * (-len(secret) % 8), casefold=True)
    mac = hmac.new(key, struct.pack(">Q", step), "sha1").digest()
    off = mac[-1] & 0x0F
    value = (struct.unpack(">I", mac[off:off + 4])[0] & 0x7FFFFFFF) % 10 ** digits
    return str(value).zfill(digits)


def totp_step(now: float | None = None, period: int = 30) -> int:
    import time

    return int((time.time() if now is None else now) // period)


def verify_totp(secret: str, code: str, now: float | None = None, window: int = 1) -> int | None:
    """The matching time step (one step of clock drift allowed either way), or None."""
    import hmac

    code = "".join(ch for ch in code if ch.isdigit())
    if len(code) != 6:
        return None
    t = totp_step(now)
    for step in range(t - window, t + window + 1):
        if hmac.compare_digest(totp_code(secret, step), code):
            return step
    return None


def new_recovery_codes(n: int = 8) -> list[str]:
    return [f"{secrets.token_hex(3)}-{secrets.token_hex(3)}" for _ in range(n)]
