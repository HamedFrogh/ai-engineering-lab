import re
from datetime import date

import pytest
from conftest import JPEG, make_user
from fastapi.testclient import TestClient

from quad.web import create_app


@pytest.fixture
def app(settings, quad):
    return create_app(settings, quad)


def client(app):
    return TestClient(app, base_url="https://testserver")


def csrf(html: str) -> str:
    return re.search(r'(?:name="csrf" value|name="csrf-token" content)="([^"]+)"', html).group(1)


def post(c: TestClient, page: str, url: str, data: dict, **kw):
    token = csrf(c.get(page).text)
    return c.post(url, data={"csrf": token, **data}, **kw)


def signup_and_verify(c: TestClient, quad, email: str, birth: str = "2004-03-01") -> None:
    r = post(
        c,
        "/signup",
        "/signup",
        {"email": email, "password": "correct horse battery", "birth_date": birth, "accept": "1"},
    )
    assert r.status_code == 200 and "Check your email" in r.text
    code = quad.mailer.last_code(email)
    r = c.post("/verify-email", data={"csrf": csrf(r.text), "email": email, "code": code})
    assert r.status_code == 200 and "Student check" in r.text  # redirected to the card upload, logged in


def test_public_pages_and_security_headers(app):
    c = client(app)
    for path in ("/", "/privacy", "/terms", "/safety", "/signup", "/login", "/forgot"):
        r = c.get(path)
        assert r.status_code == 200, path
        assert "default-src 'self'" in r.headers["content-security-policy"]
        assert r.headers["x-frame-options"] == "DENY"
    assert "privacy@your-domain.example" in c.get("/privacy").text
    assert c.get("/healthz").json() == {"ok": True}


def test_forms_without_the_csrf_token_are_refused(app):
    c = client(app)
    c.get("/signup")
    r = c.post(
        "/signup",
        data={"email": "a@demo.edu", "password": "correct horse battery", "birth_date": "2004-01-01", "accept": "1"},
    )
    assert r.status_code == 400 and "open too long" in r.text


def test_signing_up_needs_the_terms_box(app):
    c = client(app)
    r = post(
        c,
        "/signup",
        "/signup",
        {"email": "a@demo.edu", "password": "correct horse battery", "birth_date": "2004-01-01"},
    )
    assert r.status_code == 400 and "accept the terms" in r.text


def test_full_journey_from_signup_to_chat_and_report(app, quad):
    admin = client(app)
    signup_and_verify(admin, quad, "admin@demo.edu", "1990-01-01")

    aru, dana = client(app), client(app)
    for c, email in ((aru, "aru@demo.edu"), (dana, "dana@demo.edu")):
        signup_and_verify(c, quad, email)
        # Not verified yet: discovery sends them back to the card check.
        assert "Student check" in c.get("/discover").text
        r = post(c, "/verify-id", "/verify-id", {}, files={"card": ("card.jpg", JPEG, "image/jpeg")})
        assert "waiting to be checked" in r.text
        r = post(c, "/profile", "/profile", {"display_name": email[:4].title(), "study_on": "1", "courses": "csci 151"})
        assert r.status_code == 200

    # The admin sees both cards, views a photo, approves both.
    page = admin.get("/admin").text
    check_ids = re.findall(r"/admin/id/(\d+)/photo", page)
    assert len(check_ids) == 2
    photo = admin.get(f"/admin/id/{check_ids[0]}/photo")
    assert photo.content == JPEG and photo.headers["cache-control"] == "no-store"
    for cid in check_ids:
        admin.post(f"/admin/id/{cid}", data={"csrf": csrf(page), "decision": "approve"})
    assert admin.get(f"/admin/id/{check_ids[0]}/photo").status_code == 404  # deleted after review

    # They find each other in study mode and like each other.
    page = aru.get("/discover?mode=study").text
    assert "Dana" in page and "same course: csci 151" in page
    dana_id = re.search(r'name="target" value="(\d+)"', page).group(1)
    aru.post("/swipe", data={"csrf": csrf(page), "target": dana_id, "mode": "study", "action": "like"})
    page = dana.get("/discover?mode=study").text
    target = re.search(r'name="target" value="(\d+)"', page).group(1)
    r = dana.post("/swipe", data={"csrf": csrf(page), "target": target, "mode": "study", "action": "like"})
    assert "It's a match" in r.text
    match_id = re.search(r"/chat/(\d+)", str(r.url)).group(1)

    r = dana.post(f"/chat/{match_id}", data={"csrf": csrf(r.text), "body": "lab on thursday?"})
    assert "lab on thursday?" in r.text
    polled = aru.get(f"/api/chat/{match_id}").json()["messages"]
    assert polled[0]["body"] == "lab on thursday?" and polled[0]["mine"] is False
    sent = aru.post(
        f"/api/chat/{match_id}", data={"body": "yes!"}, headers={"X-CSRF-Token": csrf(aru.get("/matches").text)}
    )
    assert sent.status_code == 200

    # A stranger can't read or write the chat.
    stranger = client(app)
    signup_and_verify(stranger, quad, "timur@demo.edu")
    assert stranger.get(f"/api/chat/{match_id}").status_code in (400, 401)

    # Aru reports and blocks Dana; the admin sees the report and the shared chat.
    page = aru.get(f"/chat/{match_id}").text
    r = aru.post(
        "/report",
        data={"csrf": csrf(page), "target": dana_id, "match_id": match_id, "reason": "harassment", "also_block": "1"},
    )
    assert "Thanks for telling us" in r.text
    assert "Matches" in aru.get("/matches").text and f"/chat/{match_id}" not in aru.get("/matches").text
    report_id = re.search(r"/admin/report/(\d+)", admin.get("/admin").text).group(1)
    assert "lab on thursday?" in admin.get(f"/admin/report/{report_id}").text


def test_admin_pages_are_closed_to_everyone_else(app, quad):
    c = client(app)
    assert c.get("/admin", follow_redirects=False).status_code == 303
    signup_and_verify(c, quad, "aru@demo.edu")
    assert c.get("/admin", follow_redirects=False).status_code == 303
    assert c.get("/admin/id/1/photo").status_code == 404
    assert c.get("/metrics").status_code == 401
    assert c.get("/metrics", headers={"Authorization": "Bearer test-secret"}).status_code == 200


def test_under_18s_dont_see_dating(app, quad):
    c = client(app)
    signup_and_verify(c, quad, "teen@demo.edu", "2010-01-01")
    assert "Dating is only open to students who are 18 or over" in c.get("/dating-rules").text
    r = post(c, "/dating-rules", "/dating-rules", {"adult": "1", "rules": "1"})
    assert r.status_code == 400


def test_delete_account_from_settings(app, quad):
    c = client(app)
    signup_and_verify(c, quad, "aru@demo.edu")
    r = post(c, "/settings", "/delete-account", {"password": "correct horse battery"})
    assert "Account deleted" in r.text
    assert quad.engine.connect().execute(__import__("sqlalchemy").text("select count(*) from users")).scalar_one() == 0


def test_rate_limit_page_is_friendly(app, quad, settings):
    a = make_user(quad, "aru@demo.edu")
    b = make_user(quad, "dana@demo.edu")
    quad.swipe(a, b, "friends", like=True)
    mid = quad.swipe(b, a, "friends", like=True)
    c = client(app)
    post(c, "/login", "/login", {"email": "aru@demo.edu", "password": "correct horse battery"})
    token = csrf(c.get("/matches").text)
    codes = [
        c.post(f"/api/chat/{mid}", data={"body": "hi"}, headers={"X-CSRF-Token": token}).status_code for _ in range(12)
    ]
    assert codes.count(200) == settings.limits.messages_per_minute and codes[-1] == 429


def test_login_with_unconfirmed_email_goes_to_the_code_page(app, quad):
    quad.signup("aru@demo.edu", "correct horse battery", date(2004, 1, 1))
    c = client(app)
    r = post(c, "/login", "/login", {"email": "aru@demo.edu", "password": "correct horse battery"})
    assert "Check your email" in r.text


def test_public_demo_shows_the_code_and_passes_any_card_without_keeping_it(tmp_path):
    from quad.config import for_tests
    from quad.core import Quad

    s = for_tests(
        database_url=f"sqlite:///{tmp_path / 'demo.db'}", dev_mode=False, demo_mode=True, mail_backend="console"
    )
    q = Quad(s)
    c = client(create_app(s, q))
    assert "Public demo" in c.get("/").text
    # Real university addresses are refused in the public demo; only demo.edu works.
    r = post(
        c,
        "/signup",
        "/signup",
        {"email": "a@nu.edu.kz", "password": "correct horse battery", "birth_date": "2004-03-01", "accept": "1"},
    )
    assert r.status_code == 400
    r = post(
        c,
        "/signup",
        "/signup",
        {"email": "aru@demo.edu", "password": "correct horse battery", "birth_date": "2004-03-01", "accept": "1"},
    )
    code = q.mailer.last_code("aru@demo.edu")
    assert r.status_code == 200 and f"your code is <strong>{code}</strong>" in r.text
    r = c.post("/verify-email", data={"csrf": csrf(r.text), "email": "aru@demo.edu", "code": code})
    assert "upload any picture" in r.text
    r = c.post("/verify-id", data={"csrf": csrf(r.text)}, files={"card": ("card.jpg", JPEG, "image/jpeg")})
    assert r.status_code == 200 and "verified until" in r.text
    from sqlalchemy import select

    from quad.db import id_checks

    with q.engine.connect() as conn:
        assert conn.execute(select(id_checks.c.photo)).scalar() is None
    # Signing up again with a taken address must not show any code on screen.
    c2 = client(create_app(s, q))
    r = post(
        c2,
        "/signup",
        "/signup",
        {"email": "aru@demo.edu", "password": "correct horse battery", "birth_date": "2004-03-01", "accept": "1"},
    )
    assert "your code is" not in r.text
