"""The website: pages, sign-up, uploads, the clip editor API, buying minutes and the admin page."""

from __future__ import annotations

import pytest
from conftest import PASSWORD, csrf_of, needs_ffmpeg, sign_up
from fastapi.testclient import TestClient

from reelsmith.config import Settings
from reelsmith.jobs import Pipeline, drain
from reelsmith.store import Store
from reelsmith.web import create_app


def test_public_pages_and_headers(client):
    for path in ("/", "/pricing", "/privacy", "/terms", "/login", "/signup"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert "script-src 'self'" in r.headers["content-security-policy"]
        assert r.headers["x-frame-options"] == "DENY"
        assert " style=" not in r.text  # the CSP blocks inline styles
    assert "4,900" in client.get("/pricing").text or "4 900" in client.get("/pricing").text
    assert "You have" not in client.get("/pricing").text  # no balance shown to visitors
    assert client.get("/healthz").json()["ok"] is True
    assert client.get("/nope").status_code == 404
    assert client.get("/api/nope").json()["error"]


def test_static_files(client):
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_signup_needs_terms_and_csrf(client):
    page = client.get("/signup")
    r = client.post("/signup", data={"csrf": csrf_of(page.text), "email": "a@example.com", "password": PASSWORD})
    assert r.status_code == 400 and "accept" in r.text
    r = client.post("/signup", data={"csrf": "wrong", "email": "a@example.com", "password": PASSWORD, "accept": "1"})
    assert r.status_code == 400
    sign_up(client, "a@example.com")
    page = client.get("/app")
    assert "15 min" in page.text or "15 minutes" in page.text


def test_login_logout(client):
    sign_up(client, "a@example.com")
    csrf = csrf_of(client.get("/app").text)
    client.post("/logout", data={"csrf": csrf})
    assert client.get("/app", follow_redirects=False).status_code == 303
    page = client.get("/login")
    r = client.post("/login", data={"csrf": csrf_of(page.text), "email": "a@example.com", "password": "nope nope"})
    assert r.status_code == 400
    r = client.post("/login", data={"csrf": csrf_of(page.text), "email": "A@example.com", "password": PASSWORD},
                    follow_redirects=False)  # fmt: skip
    assert r.status_code == 303


def test_api_needs_sign_in_and_csrf(client, user):
    assert user.get("/api/projects").json()["minutes"] == 15
    token = user.headers.pop("x-csrf-token")
    assert user.post("/api/projects/sample").status_code == 403
    user.headers["x-csrf-token"] = token
    user.cookies.clear()
    assert user.get("/api/projects").status_code == 401


def test_upload_rules(user, tmp_path):
    def post(files, **data):
        return user.post("/api/projects", files=files, data={"rights": "1", **data})

    assert user.post("/api/projects", files={"file": ("a.mp4", b"x")}).status_code == 400  # rights not confirmed
    assert "MP4" in post({"file": ("a.exe", b"x")}).json()["error"]
    assert "empty" in post({"file": ("a.mp4", b"")}).json()["error"]
    assert "can't be read" in post({"file": ("a.mp4", b"not a video")}).json()["error"]


def test_upload_too_big(settings, store, pipeline):
    settings.max_upload_mb = 1
    with TestClient(create_app(settings, store, pipeline, workers=0)) as c:
        c.headers["x-csrf-token"] = sign_up(c, "a@example.com")
        r = c.post("/api/projects", files={"file": ("a.mp4", b"0" * (2 * 1024 * 1024))}, data={"rights": "1"})
        assert r.status_code == 413
    assert not list((settings.data_dir / "tmp").glob("*")) if (settings.data_dir / "tmp").exists() else True


@needs_ffmpeg
def test_full_flow_upload_edit_render_download(user, run_jobs, talk_files):
    files = {
        "file": ("my_talk.mp4", talk_files["video"].read_bytes(), "video/mp4"),
        "captions": ("talk.srt", talk_files["srt"].read_bytes(), "text/plain"),
    }
    r = user.post("/api/projects", files=files, data={"rights": "1", "language": "en"})
    assert r.status_code == 200, r.text
    pid = r.json()["id"]
    assert user.get("/api/projects").json()["minutes"] == 12
    assert user.get(f"/v/{pid}").status_code == 200
    run_jobs()
    p = user.get(f"/api/projects/{pid}?words=1").json()
    assert p["status"] == "ready" and p["title"] == "my talk"
    clip = p["clips"][0]
    assert clip["chunks"] and clip["chunks"][0]["text"]

    r = user.patch(f"/api/clips/{clip['id']}", json={"style": "pop", "edits": {"0": "New words"}, "title": "T"})
    assert r.status_code == 200 and r.json()["chunks"][0]["edited"] == "New words"
    assert user.patch(f"/api/clips/{clip['id']}", json={"start": 0, "end": 1}).status_code == 400
    assert user.patch(f"/api/clips/{clip['id']}", json={"layout": "sideways"}).status_code == 400
    assert user.patch(f"/api/clips/{clip['id']}", json={"start": "soon"}).status_code == 400

    assert user.post(f"/api/clips/{clip['id']}/render").json() == {"ok": True}
    run_jobs()
    assert user.get(f"/api/projects/{pid}").json()["clips"][0]["status"] == "done"
    v = user.get(f"/media/c/{clip['id']}/video?download=1")
    assert v.status_code == 200 and v.headers["content-type"] == "video/mp4"
    assert v.headers["content-disposition"] == 'attachment; filename="T.mp4"'
    assert "New words" in user.get(f"/media/c/{clip['id']}/srt").text
    assert user.get(f"/media/c/{clip['id']}/thumb").headers["content-type"] == "image/jpeg"
    src = user.get(f"/media/v/{pid}", headers={"range": "bytes=0-99"})
    assert src.status_code == 206 and len(src.content) == 100

    assert user.patch(f"/api/projects/{pid}", json={"title": "Renamed"}).json() == {"ok": True}
    assert user.delete(f"/api/projects/{pid}").json() == {"ok": True}
    assert user.get(f"/api/projects/{pid}").status_code == 404
    assert user.get("/api/projects").json()["minutes"] == 12  # work was done, so no refund


@needs_ffmpeg
def test_other_people_get_404(app, user, run_jobs, talk_files):
    files = {"file": ("t.mp4", talk_files["video"].read_bytes()), "captions": ("t.srt", talk_files["srt"].read_bytes())}
    pid = user.post("/api/projects", files=files, data={"rights": "1"}).json()["id"]
    run_jobs()
    cid = user.get(f"/api/projects/{pid}").json()["clips"][0]["id"]
    with TestClient(app) as bo:
        bo.headers["x-csrf-token"] = sign_up(bo, "bo@example.com")
        assert bo.get(f"/api/projects/{pid}").status_code == 404
        assert bo.get(f"/v/{pid}").status_code == 404
        assert bo.get(f"/media/v/{pid}").status_code == 404
        assert bo.get(f"/media/c/{cid}/thumb").status_code == 404
        assert bo.patch(f"/api/clips/{cid}", json={"hook": "mine"}).status_code == 404
        assert bo.post(f"/api/clips/{cid}/render").status_code == 404
        assert bo.delete(f"/api/projects/{pid}").status_code == 404
        assert bo.post(f"/api/projects/{pid}/retry").status_code == 404
    assert user.get(f"/api/projects/{pid}").json()["clips"][0]["hook"] != "mine"


@needs_ffmpeg
def test_not_enough_minutes_is_402(user, tmp_path):
    from reelsmith import media

    video = media.synth_video(tmp_path / "long.mp4", 16 * 60 + 5, width=64, height=36, tone=False)
    r = user.post("/api/projects", files={"file": ("long.mp4", video.read_bytes())}, data={"rights": "1"})
    assert r.status_code == 402 and r.json()["needed"] == 17 and r.json()["have"] == 15
    r = user.post("/api/projects", files={"file": ("long.mp4", video.read_bytes())},
                  data={"rights": "1", "use_minutes": "10"})  # fmt: skip
    assert r.status_code == 200
    assert user.get("/api/projects").json()["minutes"] == 5


def test_sample_needs_a_sample(user):
    assert user.post("/api/projects/sample").status_code == 400


def test_sample_project(sample_dir, tmp_path):
    folder, _ = sample_dir
    settings = Settings.for_tests(tmp_path / "data", sample_dir=folder)
    store = Store(settings)
    pipeline = Pipeline(store)
    with TestClient(create_app(settings, store, pipeline, workers=0)) as c:
        c.headers["x-csrf-token"] = sign_up(c, "a@example.com")
        pid = c.post("/api/projects/sample").json()["id"]
        assert c.post("/api/projects/sample").json()["id"] == pid  # one per person
        drain(pipeline)
        p = c.get(f"/api/projects/{pid}").json()
        assert p["status"] == "ready" and p["free"] and len(p["clips"]) >= 3
        assert any(c_["plan"]["layout"] == "track" for c_ in p["clips"])
        assert c.get("/api/projects").json()["minutes"] == 15  # free


def test_buying_minutes_by_manual_payment(client, user, store):
    csrf = user.headers["x-csrf-token"]
    assert "You have <b>15</b> minutes" in user.get("/pricing").text
    r = user.post("/orders", data={"csrf": csrf, "pack": "starter", "method": "kaspi"}, follow_redirects=False)
    assert r.status_code == 303
    order_url = r.headers["location"]
    page = user.get(order_url).text
    assert "RS-" in page and "Kaspi transfer" in page and "4" in page
    oid = order_url.rsplit("/", 1)[1]
    user.post(f"{order_url}/paid", data={"csrf": csrf, "note": "Ana A."})
    assert "Ana A." in user.get(order_url).text or store.order(1, oid)["status"] == "claimed"
    user.cookies.clear()

    sign_up(client, "admin@example.com")
    admin_page = client.get("/admin")
    assert admin_page.status_code == 200 and "RS-" in admin_page.text
    admin_csrf = csrf_of(admin_page.text)
    for _ in range(2):  # a double click adds the minutes once
        client.post(f"/admin/orders/{oid}", data={"csrf": admin_csrf, "action": "approve"})
    assert store.balance(1) == (15 + 120) * 60


def test_admin_page_is_for_admins_only(user):
    assert user.get("/admin", follow_redirects=False).status_code == 303
    r = user.post("/admin/orders/x", data={"csrf": user.headers["x-csrf-token"], "action": "approve"},
                  follow_redirects=False)  # fmt: skip
    assert r.headers["location"] == "/app"


def test_metrics_and_maintenance_need_the_secret(client):
    assert client.get("/metrics").status_code == 401
    assert client.post("/admin/maintenance").status_code == 401
    auth = {"authorization": "Bearer test-secret"}
    assert "reelsmith_users" in client.get("/metrics", headers=auth).text
    assert client.post("/admin/maintenance", headers=auth).json() == {"projects_cleared": 0}


def test_account_password_and_delete(user):
    csrf = user.headers["x-csrf-token"]
    assert user.get("/account").status_code == 200
    r = user.post("/account/password", data={"csrf": csrf, "old": PASSWORD, "new": "another long one"},
                  follow_redirects=False)  # fmt: skip
    assert r.headers["location"] == "/login"  # every session is signed out
    assert user.get("/account", follow_redirects=False).status_code == 303
    page = user.get("/login")
    user.post("/login", data={"csrf": csrf_of(page.text), "email": "ana@example.com", "password": "another long one"})
    csrf = csrf_of(user.get("/account").text)
    r = user.post("/account/delete", data={"csrf": csrf, "confirm": "ana@example.com"}, follow_redirects=False)
    assert r.headers["location"] == "/"
    assert user.get("/app", follow_redirects=False).status_code == 303


@pytest.mark.parametrize("path", ["/app", "/account", "/orders/x"])
def test_pages_send_signed_out_people_away(client, path):
    assert client.get(path, follow_redirects=False).status_code == 303
