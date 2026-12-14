"""Delivery: web chat (an outbox the widget polls), Telegram Bot API and WhatsApp Cloud API.

Telegram and WhatsApp only send when their tokens are set; without them, messages for those channels go to
the outbox too, so nothing is lost and the admin page shows them.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from datetime import datetime

TELEGRAM_API = "https://api.telegram.org/bot{token}/sendMessage"
WHATSAPP_API = "https://graph.facebook.com/v21.0/{phone_id}/messages"


class Sender:
    def __init__(self, db, http=None):
        self.db = db
        self.http = http
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS outbox (id INTEGER PRIMARY KEY, chat TEXT, channel TEXT, text TEXT, "
            "created TEXT, delivered INTEGER DEFAULT 0)"
        )
        self.sent: list[tuple[str, str, str]] = []

    def _client(self):
        if self.http is None:
            import httpx

            self.http = httpx.Client(timeout=15)
        return self.http

    def send(self, chat: str, text: str, now: datetime) -> str:
        channel, _, ident = chat.partition(":")
        if channel == "tg" and os.environ.get("TELEGRAM_BOT_TOKEN"):
            r = self._client().post(
                TELEGRAM_API.format(token=os.environ["TELEGRAM_BOT_TOKEN"]), json={"chat_id": ident, "text": text}
            )
            r.raise_for_status()
            self.sent.append((chat, "telegram", text))
            return "telegram"
        if channel == "wa" and os.environ.get("WHATSAPP_TOKEN") and os.environ.get("WHATSAPP_PHONE_ID"):
            r = self._client().post(
                WHATSAPP_API.format(phone_id=os.environ["WHATSAPP_PHONE_ID"]),
                headers={"Authorization": f"Bearer {os.environ['WHATSAPP_TOKEN']}"},
                json={"messaging_product": "whatsapp", "to": ident.lstrip("+"), "type": "text", "text": {"body": text}},
            )
            r.raise_for_status()
            self.sent.append((chat, "whatsapp", text))
            return "whatsapp"
        self.db.execute(
            "INSERT INTO outbox(chat, channel, text, created) VALUES (?,?,?,?)",
            (chat, channel, text, now.isoformat(timespec="minutes")),
        )
        self.sent.append((chat, "outbox", text))
        return "outbox"

    def poll(self, chat: str) -> list[str]:
        rows = self.db.execute(
            "SELECT id, text FROM outbox WHERE chat=? AND delivered=0 ORDER BY id", (chat,)
        ).fetchall()
        if rows:
            self.db.execute(
                f"UPDATE outbox SET delivered=1 WHERE id IN ({','.join('?' * len(rows))})", [r[0] for r in rows]
            )
        return [r[1] for r in rows]


def whatsapp_signature_ok(body: bytes, header: str | None) -> bool:
    """Check Meta's X-Hub-Signature-256. Without WHATSAPP_APP_SECRET every webhook is refused, because anyone
    could otherwise post fake messages and fill the calendar."""
    secret = os.environ.get("WHATSAPP_APP_SECRET")
    if not secret:
        return False
    if not header or not header.startswith("sha256="):
        return False
    want = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(want, header[7:])


def whatsapp_messages(payload: dict) -> list[tuple[str, str]]:
    """(phone, text) for every text message in a WhatsApp Cloud API webhook payload."""
    out = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            for m in change.get("value", {}).get("messages", []) or []:
                if m.get("type") == "text":
                    out.append(("+" + m["from"].lstrip("+"), m["text"]["body"]))
    return out
