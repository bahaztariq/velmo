"""Plain-text email over SMTP, used for password reset links. Off unless KERNIQ_SMTP_URL is set."""

from __future__ import annotations

import smtplib
import ssl
from email.message import EmailMessage
from urllib.parse import unquote, urlparse

from kerniq_api.config import get_settings


def configured() -> bool:
    return bool(get_settings().smtp_url)


def send(to: str, subject: str, body: str) -> None:
    s = get_settings()
    u = urlparse(s.smtp_url)
    if u.scheme not in ("smtp", "smtps") or not u.hostname:
        raise ValueError("KERNIQ_SMTP_URL must look like smtp://user:password@host:587")
    msg = EmailMessage()
    msg["From"] = s.mail_from or (unquote(u.username) if u.username and "@" in unquote(u.username) else f"kerniq@{u.hostname}")
    msg["To"], msg["Subject"] = to, subject
    msg.set_content(body)
    ctx = ssl.create_default_context()
    if u.scheme == "smtps":
        server = smtplib.SMTP_SSL(u.hostname, u.port or 465, context=ctx, timeout=20)
    else:
        server = smtplib.SMTP(u.hostname, u.port or 587, timeout=20)
        server.starttls(context=ctx)
    with server:
        if u.username:
            server.login(unquote(u.username), unquote(u.password or ""))
        server.send_message(msg)
