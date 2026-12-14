"""The website end to end, with the offline demo model."""

from __future__ import annotations

from conftest import PASSWORD, csrf_of, events, sign_up
from fastapi.testclient import TestClient

from agora.config import Settings
from agora.store import Store
from agora.web import create_app

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def chat(client, text="hello", **extra):
    r = client.post("/api/chat", json={"text": text, "model": "demo:echo", **extra})
    return r, events(r.text) if r.status_code == 200 else []


def test_pages_need_sign_in(client):
    assert client.get("/", follow_redirects=False).headers["location"] == "/login"
    assert client.get("/api/conversations").status_code == 401
    assert client.get("/healthz").json() == {"ok": True}
    assert client.get("/privacy").status_code == 200


def test_security_headers(client):
    r = client.get("/login")
    csp = r.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp
    assert r.headers["x-frame-options"] == "DENY"


def test_signup_needs_the_privacy_note_and_a_real_password(client):
    token = csrf_of(client.get("/signup").text)
    r = client.post("/signup", data={"csrf": token, "email": "a@example.com", "password": PASSWORD})
    assert r.status_code == 400 and "privacy" in r.text
    r = client.post("/signup", data={"csrf": token, "email": "a@example.com", "password": "short", "accept": "1"})
    assert r.status_code == 400 and "10 characters" in r.text
    r = client.post("/signup", data={"csrf": "wrong", "email": "a@example.com", "password": PASSWORD, "accept": "1"})
    assert r.status_code == 400


def test_closed_signup_and_invite_codes():
    s = Settings.for_tests(invite_code="tulip")
    with TestClient(create_app(s, Store(s))) as c:
        token = csrf_of(c.get("/signup").text)
        bad = {"csrf": token, "email": "a@example.com", "password": PASSWORD, "accept": "1", "invite": "rose"}
        assert c.post("/signup", data=bad).status_code == 400
        bad["invite"] = "tulip"
        assert c.post("/signup", data=bad, follow_redirects=False).status_code == 303


def test_chat_streams_and_is_saved(user):
    r, ev = chat(user, "What is 2 + 2?")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    kinds = [e["type"] for e in ev]
    assert kinds[0] == "meta" and kinds[-1] == "done" and "delta" in kinds
    cid = ev[0]["conversation_id"]
    listed = user.get("/api/conversations").json()["conversations"]
    assert listed[0]["id"] == cid and listed[0]["title"].startswith("What is 2")
    conv = user.get(f"/api/conversations/{cid}").json()
    assert [m["role"] for m in conv["messages"]] == ["user", "assistant"]
    # follow-up in the same chat
    _, ev2 = chat(user, "and 3 + 3?", conversation_id=cid)
    assert ev2[-1]["status"] == "done"
    assert len(user.get(f"/api/conversations/{cid}").json()["messages"]) == 4


def test_chat_needs_the_csrf_header(user):
    del user.headers["x-csrf-token"]
    r = user.post("/api/chat", json={"text": "hi", "model": "demo:echo"})
    assert r.status_code == 403


def test_rename_search_export_delete(user):
    _, ev = chat(user, "Tell me about tulips")
    cid = ev[0]["conversation_id"]
    assert user.patch(f"/api/conversations/{cid}", json={"title": "Flowers"}).json() == {"ok": True}
    assert user.get("/api/conversations", params={"q": "tulips"}).json()["conversations"][0]["id"] == cid
    assert user.get("/api/conversations", params={"q": "zebras"}).json()["conversations"] == []
    md = user.get(f"/api/conversations/{cid}/export")
    assert "Flowers" in md.headers["content-disposition"] and "tulips" in md.text
    assert user.delete(f"/api/conversations/{cid}").json() == {"ok": True}
    assert user.get(f"/api/conversations/{cid}").status_code == 404


def test_uploads_are_private_and_used_in_the_answer(user, app):
    up = user.post("/api/uploads", files={"file": ("notes.txt", b"The secret word is marigold.", "text/plain")})
    assert up.status_code == 200 and up.json()["kind"] == "text"
    aid = up.json()["id"]
    img = user.post("/api/uploads", files={"file": ("cat.png", PNG, "image/png")}).json()
    assert img["kind"] == "image"
    _, ev = chat(user, "What is the secret word?", attachments=[aid])
    assert ev[-1]["status"] == "done"

    with TestClient(app) as other:
        other.headers["x-csrf-token"] = sign_up(other, "bo@example.com")
        assert other.get(f"/api/uploads/{aid}").status_code == 404
        assert other.get(f"/api/uploads/{img['id']}").status_code == 404
        r = other.post("/api/chat", json={"text": "steal", "model": "demo:echo", "attachments": [aid]})
        assert r.status_code == 400  # someone else's file is not attachable


def test_people_cannot_see_or_touch_each_others_chats(user, app):
    _, ev = chat(user, "my private plans")
    cid = ev[0]["conversation_id"]
    with TestClient(app) as other:
        other.headers["x-csrf-token"] = sign_up(other, "bo@example.com")
        assert other.get(f"/api/conversations/{cid}").status_code == 404
        assert other.get(f"/api/conversations/{cid}/export").status_code == 404
        assert other.patch(f"/api/conversations/{cid}", json={"title": "x"}).status_code == 404
        assert other.delete(f"/api/conversations/{cid}").status_code == 404
        r = other.post("/api/chat", json={"text": "hi", "model": "demo:echo", "conversation_id": cid})
        assert r.status_code == 404
        assert other.get("/api/conversations").json()["conversations"] == []
    assert user.get(f"/api/conversations/{cid}").status_code == 200


def test_message_limit_answers_429_with_a_wait(settings):
    settings.limits.messages_per_minute = 2
    with TestClient(create_app(settings, Store(settings))) as c:
        c.headers["x-csrf-token"] = sign_up(c, "ana@example.com")
        assert chat(c)[0].status_code == 200
        assert chat(c)[0].status_code == 200
        r, _ = chat(c)
        assert r.status_code == 429 and r.json()["retry_after"] > 0
        assert "faster" in r.json()["error"]


def test_models_list_offers_the_demo_offline(user):
    models = user.get("/api/models").json()
    assert models["default"] == "demo:echo"
    assert [m["id"] for m in models["models"]] == ["demo:echo"]


def test_bad_json_is_a_400_not_a_crash(user):
    for path in ("/api/chat", "/api/password", "/api/delete-account"):
        r = user.post(path, content=b"{not json", headers={"content-type": "application/json"})
        assert r.status_code == 400, path


def test_change_password_and_delete_account(user):
    r = user.post("/api/password", json={"old": "wrong password!!", "new": "another good one"})
    assert r.status_code == 400
    assert user.post("/api/password", json={"old": PASSWORD, "new": "another good one"}).json() == {"ok": True}
    assert user.post("/api/delete-account", json={"confirm": "someone@else.com"}).status_code == 400
    assert user.post("/api/delete-account", json={"confirm": "ana@example.com"}).json() == {"ok": True}
    assert user.get("/api/conversations").status_code == 401


def test_admin_page_and_disabling_a_person(app):
    with TestClient(app) as admin, TestClient(app) as ana:
        sign_up(admin, "admin@example.com")
        ana.headers["x-csrf-token"] = sign_up(ana, "ana@example.com")
        page = admin.get("/admin")
        assert page.status_code == 200 and "ana@example.com" in page.text
        assert ana.get("/admin", follow_redirects=False).status_code == 303
        uid = next(u["id"] for u in app.state.store.admin_users() if u["email"] == "ana@example.com")
        r = admin.post(f"/admin/users/{uid}", data={"csrf": csrf_of(page.text), "action": "disable"})
        assert r.status_code == 200
        assert ana.get("/api/conversations").status_code == 401


def test_metrics_and_maintenance_need_the_secret(client):
    assert client.get("/metrics").status_code == 401
    r = client.get("/metrics", headers={"authorization": "Bearer test-secret"})
    assert "agora_users" in r.text
    assert client.post("/admin/maintenance", headers={"authorization": "Bearer test-secret"}).status_code == 200


def test_the_markdown_renderer_and_app_script_are_served(client):
    assert client.get("/static/markdown.js").status_code == 200
    assert client.get("/static/app.js").status_code == 200
