import hashlib
import hmac
import json
from datetime import datetime, timedelta

import pytest
from conftest import NOW
from fastapi.testclient import TestClient

from zapis.config import validate
from zapis.service import create_app


class Clock:
    def __init__(self):
        self.t = NOW

    def __call__(self):
        return self.t


class FakeHttp:
    def __init__(self):
        self.calls = []

    def post(self, url, json=None, headers=None):
        self.calls.append((url, json, headers))

        class R:
            def raise_for_status(self):
                return None

        return R()


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("ZAPIS_ADMIN_KEY", "admin-secret")
    for k in ("TELEGRAM_BOT_TOKEN", "WHATSAPP_TOKEN", "WHATSAPP_PHONE_ID", "WHATSAPP_APP_SECRET"):
        monkeypatch.delenv(k, raising=False)
    clock, http = Clock(), FakeHttp()
    app = create_app(db_path=":memory:", clock=clock, http=http, tick_seconds=0)
    with TestClient(app) as c:
        yield c, clock, http, monkeypatch


def book(c, session="abcdef1"):
    for text in ("manicure tomorrow at 11:00", "Sam, +7 701 000 11 22", "yes"):
        r = c.post("/api/chat", json={"session": session, "text": text})
        assert r.status_code == 200
    return r.json()["reply"]


def test_widget_health_and_web_booking(env):
    c, *_ = env
    assert c.get("/healthz").json()["ok"]
    assert "Aru Beauty Studio" in c.get("/").text
    assert "Done" in book(c)
    assert "zapis_bookings_total 1" in c.get("/metrics").text


def test_session_id_is_validated(env):
    c, *_ = env
    assert c.post("/api/chat", json={"session": "x", "text": "hi"}).status_code == 422
    assert c.post("/api/chat", json={"session": "../../etc", "text": "hi"}).status_code == 422


def test_admin_needs_key(env):
    c, *_ = env
    assert c.get("/api/admin/day").status_code == 401
    assert c.get("/api/admin/day", headers={"Authorization": "Bearer wrong"}).status_code == 401
    book(c)
    day = c.get("/api/admin/day?day=2026-12-15", headers={"Authorization": "Bearer admin-secret"}).json()
    assert len(day["bookings"]) == 1
    assert "Sam" in c.get("/api/admin/export.csv?key=admin-secret").text
    assert "Sam" in c.get("/admin?day=2026-12-15&key=admin-secret").text


def test_tick_sends_reminder_to_outbox_once(env):
    c, clock, *_ = env
    book(c, "sess1234")
    clock.t = datetime(2026, 12, 15, 11) - timedelta(hours=24)
    auth = {"Authorization": "Bearer admin-secret"}
    assert c.post("/api/admin/tick", headers=auth).json()["reminders"] == 1
    assert c.post("/api/admin/tick", headers=auth).json()["reminders"] == 0
    msgs = c.get("/api/chat/sess1234/outbox").json()["messages"]
    assert len(msgs) == 1 and "11:00" in msgs[0]
    assert c.get("/api/chat/sess1234/outbox").json()["messages"] == []


def test_telegram_webhook_needs_secret_and_sends(env):
    c, _, http, mp = env
    upd = {"message": {"chat": {"id": 42}, "text": "привет"}}
    assert c.post("/telegram/anything", json=upd).status_code == 403
    mp.setenv("TELEGRAM_WEBHOOK_SECRET", "s3cret")
    mp.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    assert c.post("/telegram/s3cret", json=upd, headers={"X-Telegram-Bot-Api-Secret-Token": "bad"}).status_code == 403
    assert c.post("/telegram/s3cret", json=upd, headers={"X-Telegram-Bot-Api-Secret-Token": "s3cret"}).json()["ok"]
    url, body, _ = http.calls[-1]
    assert url.endswith("/bot123:abc/sendMessage") and body["chat_id"] == "42" and body["text"]


def test_whatsapp_verify_signature_and_reply(env):
    c, _, http, mp = env
    mp.setenv("WHATSAPP_VERIFY_TOKEN", "vt")
    assert c.get("/whatsapp?hub.mode=subscribe&hub.verify_token=vt&hub.challenge=777").text == "777"
    assert c.get("/whatsapp?hub.mode=subscribe&hub.verify_token=no&hub.challenge=777").status_code == 403
    payload = {
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "messages": [
                                {"from": "77011234567", "type": "text", "text": {"body": "маникюр завтра в 11:00"}}
                            ]
                        }
                    }
                ]
            }
        ]
    }
    body = json.dumps(payload).encode()
    # no app secret set: refused, so nobody can post fake messages
    assert c.post("/whatsapp", content=body, headers={"Content-Type": "application/json"}).status_code == 403
    mp.setenv("WHATSAPP_APP_SECRET", "appsecret")
    mp.setenv("WHATSAPP_TOKEN", "tok")
    mp.setenv("WHATSAPP_PHONE_ID", "555")
    sig = "sha256=" + hmac.new(b"appsecret", body, hashlib.sha256).hexdigest()
    bad = {"Content-Type": "application/json", "X-Hub-Signature-256": "sha256=00"}
    assert c.post("/whatsapp", content=body, headers=bad).status_code == 403
    ok = {"Content-Type": "application/json", "X-Hub-Signature-256": sig}
    assert c.post("/whatsapp", content=body, headers=ok).json()["ok"]
    url, sent, headers = http.calls[-1]
    assert "/555/messages" in url and sent["to"] == "77011234567" and headers["Authorization"] == "Bearer tok"
    # the phone came from WhatsApp, so the assistant asks only for the name
    assert "имя" in sent["text"]["body"].lower() or "зовут" in sent["text"]["body"].lower()


def test_config_validation(biz):
    raw = json.loads((__import__("zapis.config", fromlist=["DEFAULT"]).DEFAULT).read_text(encoding="utf-8"))
    assert validate(raw) == []
    raw["services"][0]["minutes"] = 0
    raw["staff"][0]["services"].append("nope")
    problems = validate(raw)
    assert any("minutes" in p for p in problems) and any("nope" in p for p in problems)
