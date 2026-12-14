from conftest import needs_ffmpeg, sign_up


def test_pages_and_security_headers(client):
    r = client.get("/login")
    assert r.status_code == 200
    csp = r.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp.split("script-src")[1].split(";")[0]
    assert r.headers["permissions-policy"].startswith("microphone=(self)")
    assert client.get("/privacy").status_code == 200
    assert client.get("/healthz").json()["ok"] is True
    assert client.get("/", follow_redirects=False).status_code == 303  # signed out goes to the sign-in page


def test_home_shows_the_recording_notice(user):
    page = user.get("/").text
    assert "Tell everyone you're recording" in page
    assert '<input type="checkbox" id="consent-check" required>' in page


def test_api_needs_sign_in_and_csrf(client, user):
    assert user.get("/api/notes").status_code == 200
    token = user.headers.pop("x-csrf-token")
    assert user.post("/api/notes", json={"consent": True}).status_code == 403
    user.headers["x-csrf-token"] = token
    client.cookies.clear()
    assert client.get("/api/notes").status_code == 401


def test_recording_needs_consent_set_to_true(user):
    assert user.post("/api/notes", json={}).status_code == 400
    assert user.post("/api/notes", json={"consent": "true"}).status_code == 400
    r = user.post("/api/notes", json={"consent": True})
    assert r.status_code == 200 and r.json()["next_seq"] == 0


@needs_ffmpeg
def test_record_in_pieces_then_read_the_note(user, tone, run_jobs):
    data = tone(20, "webm").read_bytes()
    nid = user.post("/api/notes", json={"consent": True, "language": "en"}).json()["id"]
    pieces = [data[i : i + 9000] for i in range(0, len(data), 9000)]
    for seq, piece in enumerate(pieces):
        assert user.put(f"/api/notes/{nid}/chunks/{seq}", content=piece).json()["next_seq"] == seq + 1
    early = user.put(f"/api/notes/{nid}/chunks/{len(pieces) + 3}", content=b"x")
    assert early.status_code == 409 and early.json()["next_seq"] == len(pieces)
    assert user.get(f"/api/notes/{nid}/export/md").status_code == 409  # not finished yet
    assert user.post(f"/api/notes/{nid}/finish").status_code == 200
    assert user.post(f"/api/notes/{nid}/finish").status_code == 200  # Stop pressed twice
    run_jobs()
    note = user.get(f"/api/notes/{nid}").json()
    assert note["status"] == "done" and note["segments"] and note["summary"]["action_items"]
    assert note["has_audio"] is False  # not kept unless asked
    for fmt in ("md", "txt", "srt", "vtt", "pdf"):
        r = user.get(f"/api/notes/{nid}/export/{fmt}")
        assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    assert user.get(f"/api/notes/{nid}/export/docx").status_code == 404
    assert user.get("/api/notes?q=pricing").json()["notes"][0]["id"] == nid


@needs_ffmpeg
def test_upload_keeps_audio_when_asked_and_others_cannot_see_it(app, user, tone, run_jobs):
    from fastapi.testclient import TestClient

    path = tone(12, "mp3")
    r = user.post(
        "/api/notes/upload",
        files={"file": ("talk.mp3", path.read_bytes(), "audio/mpeg")},
        data={"consent": "1", "keep_audio": "1", "language": "en"},
    )
    assert r.status_code == 200, r.text
    nid = r.json()["id"]
    run_jobs()
    assert user.get(f"/api/notes/{nid}").json()["has_audio"] is True
    assert user.get(f"/api/notes/{nid}/audio").status_code == 200

    with TestClient(app) as other:
        other.headers["x-csrf-token"] = sign_up(other, "ben@example.com")
        for method, url in (
            ("get", f"/api/notes/{nid}"),
            ("get", f"/api/notes/{nid}/audio"),
            ("get", f"/api/notes/{nid}/export/md"),
            ("delete", f"/api/notes/{nid}"),
        ):
            assert getattr(other, method)(url).status_code == 404
        assert other.get("/api/notes").json()["notes"] == []


def test_upload_without_consent_or_not_audio(user):
    files = {"file": ("x.mp3", b"not audio at all", "audio/mpeg")}
    assert user.post("/api/notes/upload", files=files, data={}).status_code == 400
    assert user.post("/api/notes/upload", files=files, data={"consent": "1"}).status_code == 400
    assert user.get("/api/notes").json()["notes"] == []


def test_rename_and_delete(user):
    nid = user.post("/api/notes", json={"consent": True}).json()["id"]
    assert user.patch(f"/api/notes/{nid}", json={"title": "Biology lecture 4"}).status_code == 200
    assert user.get(f"/api/notes/{nid}").json()["title"] == "Biology lecture 4"
    assert user.delete(f"/api/notes/{nid}").status_code == 200
    assert user.get(f"/api/notes/{nid}").status_code == 404


def test_metrics_need_the_secret(client):
    assert client.get("/metrics").status_code == 401
    r = client.get("/metrics", headers={"authorization": "Bearer test-secret"})
    assert r.status_code == 200 and "minutes_notes" in r.text
