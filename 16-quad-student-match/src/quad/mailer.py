"""Sending verification and reset codes: SMTP for real use, console or memory for development and tests."""

from __future__ import annotations

import logging
import smtplib
from dataclasses import dataclass, field
from email.message import EmailMessage

from .config import Settings

log = logging.getLogger("quad.mail")


@dataclass
class Mailer:
    settings: Settings
    outbox: list[tuple[str, str, str]] = field(default_factory=list)

    def send(self, to: str, subject: str, body: str) -> None:
        backend = self.settings.mail_backend
        if backend == "memory":
            self.outbox.append((to, subject, body))
            return
        if backend == "console":
            log.warning("DEV MAIL to %s | %s | %s", to, subject, body.replace("\n", " / "))
            self.outbox.append((to, subject, body))
            del self.outbox[:-500]  # a long-running demo must not grow this forever
            return
        msg = EmailMessage()
        msg["From"] = self.settings.mail_from
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content(body)
        with smtplib.SMTP(self.settings.smtp_host, self.settings.smtp_port, timeout=20) as smtp:
            smtp.starttls()
            if self.settings.smtp_user:
                smtp.login(self.settings.smtp_user, self.settings.smtp_password)
            smtp.send_message(msg)

    def code_in_newest(self, to: str) -> str | None:
        """The code in the newest message to an address, or None if that message has no code.
        The public demo shows this on screen, so an old code is never shown again."""
        for addr, _subject, body in reversed(self.outbox):
            if addr == to:
                return next((w for w in body.split() if len(w) == 6 and w.isdigit()), None)
        return None

    def last_code(self, to: str) -> str | None:
        """For tests and the dev console: the newest 6-digit code sent to an address."""
        for addr, _subject, body in reversed(self.outbox):
            if addr == to:
                for word in body.split():
                    if len(word) == 6 and word.isdigit():
                        return word
        return None
