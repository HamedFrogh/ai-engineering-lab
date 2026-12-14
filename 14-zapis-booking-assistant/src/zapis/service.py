"""HTTP API: web chat, Telegram and WhatsApp webhooks, the admin view, and the reminder/waitlist tick."""

from __future__ import annotations

import asyncio
import contextlib
import os
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .channels import Sender, whatsapp_messages, whatsapp_signature_ok
from .config import Business, load
from .dialog import Dialog
from .engine import BookingError, Engine
from .texts import fmt_when

STATIC = Path(__file__).with_name("static")


class ChatIn(BaseModel):
    session: str = Field(min_length=6, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    text: str = Field(min_length=1, max_length=1000)


class StatusIn(BaseModel):
    status: str


def create_app(
    business: Business | None = None,
    db_path: str | None = None,
    clock: Callable[[], datetime] | None = None,
    extractor=None,
    http=None,
    tick_seconds: float | None = None,
) -> FastAPI:
    b = business or load(os.environ.get("ZAPIS_BUSINESS"))
    tz = ZoneInfo(b.timezone)
    fixed = os.environ.get("ZAPIS_NOW")  # a frozen clock for demos and the CI smoke test
    if clock is None and fixed:
        frozen = datetime.fromisoformat(fixed)
        clock = lambda: frozen  # noqa: E731
    now = clock or (lambda: datetime.now(tz).replace(tzinfo=None, second=0, microsecond=0))
    engine = Engine(b, db_path or os.environ.get("ZAPIS_DB", "zapis.db"))
    dialog = Dialog(engine, extractor)
    sender = Sender(engine.db, http)
    lock = threading.Lock()
    counters = {"messages": 0, "bookings": 0, "reminders": 0, "waitlist_offers": 0}
    admin_key = os.environ.get("ZAPIS_ADMIN_KEY", "")
    every = tick_seconds if tick_seconds is not None else float(os.environ.get("ZAPIS_TICK_SECONDS", "60"))

    def admin(authorization: str | None = Header(default=None), key: str | None = None) -> None:
        given = (authorization or "").removeprefix("Bearer ").strip() or (key or "")
        if not admin_key or given != admin_key:
            raise HTTPException(401, "admin key required (set ZAPIS_ADMIN_KEY)")

    def talk(chat: str, text: str, phone: str | None, channel: str) -> str:
        with lock:
            counters["messages"] += 1
            before = engine.db.execute("SELECT COUNT(*) FROM bookings").fetchone()[0]
            reply = dialog.handle(chat, text, now(), phone=phone, channel=channel)
            counters["bookings"] += engine.db.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] - before
            return reply

    def tick() -> dict:
        t = now()
        with lock:
            sent = 0
            for bk in engine.reminders_due(t):
                if bk["chat"]:
                    sender.send(bk["chat"], dialog.reminder_text(bk), t)
                    sent += 1
            offers = 0
            for o in engine.waitlist_offers(t):
                if o["chat"]:
                    sender.send(o["chat"], dialog.offer_waitlist(o["chat"], o, t), t)
                    offers += 1
            counters["reminders"] += sent
            counters["waitlist_offers"] += offers
        return {"reminders": sent, "waitlist_offers": offers, "at": t.isoformat(timespec="minutes")}

    @asynccontextmanager
    async def lifespan(app):
        task = None
        if every > 0:

            async def loop():
                while True:
                    await asyncio.sleep(every)
                    with contextlib.suppress(Exception):  # keep ticking if one send fails
                        await asyncio.to_thread(tick)

            task = asyncio.create_task(loop())
        yield
        if task:
            task.cancel()

    app = FastAPI(title=f"Zapis: {b.name}", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True, "business": b.name, "now": now().isoformat(timespec="minutes")}

    @app.get("/", response_class=HTMLResponse)
    def widget() -> str:
        return (STATIC / "index.html").read_text(encoding="utf-8").replace("{{BUSINESS}}", b.name)

    @app.post("/api/chat")
    def chat(m: ChatIn) -> dict:
        return {"reply": talk(f"web:{m.session}", m.text, None, "web")}

    @app.get("/api/chat/{session}/outbox")
    def outbox(session: str) -> dict:
        return {"messages": sender.poll(f"web:{session}")}

    @app.post("/telegram/{secret}")
    async def telegram(
        secret: str, request: Request, x_telegram_bot_api_secret_token: str | None = Header(default=None)
    ) -> dict:
        want = os.environ.get("TELEGRAM_WEBHOOK_SECRET", "")
        if not want or secret != want or (x_telegram_bot_api_secret_token not in (None, want)):
            raise HTTPException(403, "bad webhook secret")
        upd = await request.json()
        msg = upd.get("message") or upd.get("edited_message") or {}
        text, chat_id = msg.get("text"), (msg.get("chat") or {}).get("id")
        if not text or chat_id is None:
            return {"ok": True, "ignored": True}
        reply = await asyncio.to_thread(talk, f"tg:{chat_id}", text, None, "telegram")
        await asyncio.to_thread(sender.send, f"tg:{chat_id}", reply, now())
        return {"ok": True}

    @app.get("/whatsapp", response_class=PlainTextResponse)
    def whatsapp_verify(request: Request) -> str:
        q = request.query_params
        if q.get("hub.mode") == "subscribe" and q.get("hub.verify_token") == os.environ.get("WHATSAPP_VERIFY_TOKEN"):
            return q.get("hub.challenge", "")
        raise HTTPException(403, "verification failed")

    @app.post("/whatsapp")
    async def whatsapp(request: Request, x_hub_signature_256: str | None = Header(default=None)) -> dict:
        body = await request.body()
        if not whatsapp_signature_ok(body, x_hub_signature_256):
            raise HTTPException(403, "bad signature")
        for phone, text in whatsapp_messages(await request.json()):
            chat = f"wa:{phone}"
            reply = await asyncio.to_thread(talk, chat, text, phone, "whatsapp")
            await asyncio.to_thread(sender.send, chat, reply, now())
        return {"ok": True}

    @app.post("/api/admin/tick", dependencies=[Depends(admin)])
    def admin_tick() -> dict:
        return tick()

    @app.get("/api/admin/day", dependencies=[Depends(admin)])
    def admin_day(day: date | None = None) -> dict:
        d = day or now().date()
        return {"day": d.isoformat(), "bookings": engine.day_schedule(d)}

    @app.post("/api/admin/bookings/{booking_id}/status", dependencies=[Depends(admin)])
    def admin_status(booking_id: int, s: StatusIn) -> dict:
        try:
            return engine.mark(booking_id, s.status)
        except BookingError as err:
            raise HTTPException(422, err.code) from err

    @app.get("/api/admin/handoffs", dependencies=[Depends(admin)])
    def admin_handoffs() -> dict:
        rows = engine.db.execute("SELECT key, text, created FROM handoffs ORDER BY id DESC LIMIT 100").fetchall()
        return {"handoffs": [{"chat": k, "text": t, "created": c} for k, t, c in rows]}

    @app.get("/api/admin/export.csv", response_class=PlainTextResponse, dependencies=[Depends(admin)])
    def admin_export() -> str:
        return engine.export_csv()

    @app.get("/admin", response_class=HTMLResponse, dependencies=[Depends(admin)])
    def admin_page(day: date | None = None) -> str:
        d = day or now().date()
        rows = (
            "".join(
                f"<tr><td>{fmt_when(datetime.fromisoformat(x['start']), 'en')}</td><td>{b.staff[x['staff']].name}</td>"
                f"<td>{b.services[x['service']].names['en']}</td><td>{_esc(x['client'])}</td><td>{_esc(x['phone'])}</td>"
                f"<td>{x['channel']}</td><td>{x['id']}</td></tr>"
                for x in engine.day_schedule(d)
            )
            or "<tr><td colspan=7>No bookings</td></tr>"
        )
        return (
            f"<!doctype html><meta charset=utf-8><title>{_esc(b.name)} schedule</title>"
            "<style>body{font:14px system-ui;margin:2em}td,th{padding:4px 10px;border-bottom:1px solid #ddd}"
            "</style>"
            f"<h1>{_esc(b.name)}: {d.isoformat()}</h1><table><tr><th>Time</th><th>Staff</th><th>Service</th>"
            f"<th>Client</th><th>Phone</th><th>Channel</th><th>#</th></tr>{rows}</table>"
        )

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        with lock:
            return "".join(f"# TYPE zapis_{k}_total counter\nzapis_{k}_total {v}\n" for k, v in counters.items())

    app.state.engine, app.state.dialog, app.state.sender, app.state.tick = engine, dialog, sender, tick
    return app


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
