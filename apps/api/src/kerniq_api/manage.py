"""Server-side admin commands, run inside the API container by the CLI:

    python -m kerniq_api.manage reset-link <email>
"""

from __future__ import annotations

import asyncio
import sys

from sqlalchemy import select


async def _reset_link(email: str) -> int:
    from kerniq_api.config import get_settings
    from kerniq_api.db import SessionLocal
    from kerniq_api.models import User
    from kerniq_api.routers.account import RESET_HOURS, _new_reset

    async with SessionLocal() as db:
        user = await db.scalar(select(User).where(User.email == email.lower()))
        if user is None:
            print(f"No account with the email {email}", file=sys.stderr)
            return 1
        token = await _new_reset(db, user)
        await db.commit()
    base = get_settings().public_url.rstrip("/") or "http://localhost:<port>"
    print(f"{base}/reset-password?token={token}")
    print(f"Works once, for {RESET_HOURS} hours.")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "reset-link":
        return asyncio.run(_reset_link(argv[1]))
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
