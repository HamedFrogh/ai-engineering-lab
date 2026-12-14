"""The website: sign-in pages, the notes list with the recorder and uploader, a note page, a JSON API behind them,
and an admin page. Background workers that transcribe and summarise run inside the same process by default."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import shutil
import tempfile
from importlib import resources
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import audio, export, quota
from .config import Settings
from .jobs import Pipeline, Worker
from .security import new_token
from .store import MAX_CHUNK_BYTES, NotFound, OutOfOrder, Store, StoreError

log = logging.getLogger("minutes.web")
SESSION_COOKIE = "minutes_session"
ANON_CSRF_COOKIE = "minutes_csrf"
LIMIT_TEXT = {
    "notes": "You've started a lot of notes today. Try again tomorrow.",
    "minutes": "You've used today's transcription minutes. They come back over the next 24 hours.",
}
LANGUAGES = [("", "Detect automatically"), ("en", "English"), ("ru", "Russian"), ("kk", "Kazakh"), ("fr", "French")]


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return (fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "-"))[:64]


def _err(message: str, status: int = 400, **extra) -> JSONResponse:
    return JSONResponse({"error": message, **extra}, status_code=status)


def _truthy(value: Any) -> bool:
    return value is True or str(value).lower() in ("1", "true", "yes", "on")


def create_app(
    settings: Settings | None = None,
    store: Store | None = None,
    pipeline: Pipeline | None = None,
    workers: int | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    store = store or Store(settings)
    pipeline = pipeline or Pipeline(store)  # fails here, at start-up, if transcription isn't set up
    n_workers = settings.workers if workers is None else workers
    templates = Jinja2Templates(directory=str(resources.files("minutes").joinpath("templates")))
    templates.env.globals.update(site=settings.site_name, transcriber=getattr(pipeline.transcriber, "name", ""))
    tmp_dir = settings.data_dir / "incoming"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        running = [Worker(pipeline).start() for _ in range(n_workers)]

        async def housekeeping():
            while True:
                try:
                    await asyncio.to_thread(store.maintenance)
                except Exception:
                    log.exception("maintenance failed")
                await asyncio.sleep(3600)

        task = asyncio.create_task(housekeeping())
        yield
        task.cancel()
        for w in running:
            w.stop.set()
        for w in running:
            await asyncio.to_thread(w.join, 5)

    app = FastAPI(title=settings.site_name, docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.store = store
    app.state.pipeline = pipeline
    app.mount("/static", StaticFiles(directory=str(resources.files("minutes").joinpath("static"))), name="static")

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; media-src 'self' blob:; style-src 'self'; "
            "script-src 'self'; connect-src 'self'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Permissions-Policy"] = "microphone=(self), camera=(), geolocation=()"
        if not request.url.path.startswith("/static"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    # ------------------------------------------------------------------ helpers
    def current(request: Request):
        return store.session(request.cookies.get(SESSION_COOKIE))

    def anon_csrf(request: Request) -> str:
        token = request.cookies.get(ANON_CSRF_COOKIE)
        if not token:
            token = new_token()
            request.state.new_anon_csrf = token
        return token

    def render(request: Request, name: str, status_code: int = 200, **ctx) -> HTMLResponse:
        sess = current(request)
        ctx.setdefault("user", sess[0] if sess else None)
        ctx["csrf"] = sess[1] if sess else anon_csrf(request)
        resp = templates.TemplateResponse(request, name, ctx, status_code=status_code)
        new = getattr(request.state, "new_anon_csrf", None)
        if new:
            resp.set_cookie(ANON_CSRF_COOKIE, new, httponly=True, samesite="lax", secure=settings.secure_cookies)
        return resp

    async def form_checked(request: Request) -> dict[str, Any]:
        form = await request.form()
        sent = str(form.get("csrf") or "")
        sess = current(request)
        expected = sess[1] if sess else request.cookies.get(ANON_CSRF_COOKIE, "")
        if not expected or not hmac.compare_digest(sent, expected):
            raise StoreError("This page was open too long. Refresh it and try again.")
        return {k: str(form.get(k) or "") for k in form}

    def api_user(request: Request):
        """The signed-in user for an API call, with the CSRF header checked on anything that changes data."""
        sess = current(request)
        if not sess:
            return None, _err("Sign in again.", 401)
        if request.method not in ("GET", "HEAD"):
            sent = request.headers.get("x-csrf-token", "")
            if not hmac.compare_digest(sent, sess[1]):
                return None, _err("Refresh the page and try again.", 403)
        return sess[0], None

    async def json_body(request: Request) -> dict:
        try:
            body = await request.json()
        except ValueError:
            return {}
        return body if isinstance(body, dict) else {}

    def go(path: str) -> RedirectResponse:
        return RedirectResponse(path, status_code=303)

    def bearer_ok(request: Request) -> bool:
        return hmac.compare_digest(request.headers.get("authorization", ""), f"Bearer {settings.secret_key}")

    def signed_in(resp: Response, token: str) -> Response:
        resp.set_cookie(
            SESSION_COOKIE, token, httponly=True, samesite="lax", secure=settings.secure_cookies, max_age=30 * 86400
        )
        return resp

    async def read_capped(request: Request, cap: int) -> bytes | None:
        """The request body, or None if it is bigger than cap (read no further than that)."""
        buf = bytearray()
        async for part in request.stream():
            buf += part
            if len(buf) > cap:
                return None
        return bytes(buf)

    # ------------------------------------------------------------------ pages
    @app.get("/healthz")
    def healthz():
        return {"ok": True, "ffmpeg": audio.available()}

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request):
        sess = current(request)
        if not sess:
            return go("/login")
        return render(request, "app.html", languages=LANGUAGES, usage=store.usage_summary(sess[0]))

    @app.get("/notes/{note_id}", response_class=HTMLResponse)
    def note_page(request: Request, note_id: str):
        sess = current(request)
        if not sess:
            return go("/login")
        try:
            note = store.note(sess[0].id, note_id)
        except NotFound:
            return render(request, "missing.html", 404)
        return render(request, "note.html", note=note)

    @app.get("/privacy", response_class=HTMLResponse)
    def privacy(request: Request):
        return render(request, "privacy.html", transcriber_kind=getattr(pipeline.transcriber, "name", ""))

    @app.get("/login", response_class=HTMLResponse)
    def login_page(request: Request):
        if current(request):
            return go("/")
        return render(request, "login.html", form={})

    @app.post("/login")
    async def login(request: Request):
        try:
            data = await form_checked(request)
            token, _ = await asyncio.to_thread(
                store.login, data.get("email", ""), data.get("password", ""), _client_ip(request)
            )
        except StoreError as e:
            form = await request.form()
            return render(request, "login.html", 400, error=str(e), form={"email": form.get("email", "")})
        return signed_in(go("/"), token)

    @app.get("/signup", response_class=HTMLResponse)
    def signup_page(request: Request):
        return render(request, "signup.html", form={}, invite=bool(settings.invite_code), open=settings.open_signup)

    @app.post("/signup")
    async def signup(request: Request):
        try:
            data = await form_checked(request)
            if data.get("accept") != "1":
                raise StoreError("Please read and accept the privacy and recording note.")
            await asyncio.to_thread(
                store.signup,
                data.get("email", ""),
                data.get("password", ""),
                data.get("invite", ""),
                _client_ip(request),
            )
            token, _ = await asyncio.to_thread(store.login, data["email"], data["password"], _client_ip(request))
        except StoreError as e:
            form = await request.form()
            return render(
                request,
                "signup.html",
                400,
                error=str(e),
                form={"email": form.get("email", "")},
                invite=bool(settings.invite_code),
                open=settings.open_signup,
            )
        return signed_in(go("/"), token)

    @app.post("/logout")
    async def logout(request: Request):
        try:
            await form_checked(request)
        except StoreError:
            return go("/")
        store.logout(request.cookies.get(SESSION_COOKIE))
        resp = go("/login")
        resp.delete_cookie(SESSION_COOKIE)
        return resp

    # ------------------------------------------------------------------ API: account
    @app.get("/api/me")
    def me(request: Request):
        user, err = api_user(request)
        if err:
            return err
        return {"email": user.email, "is_admin": user.is_admin, "usage": store.usage_summary(user)}

    @app.post("/api/password")
    async def password(request: Request):
        user, err = api_user(request)
        if err:
            return err
        body = await json_body(request)
        try:
            await asyncio.to_thread(store.change_password, user.id, str(body.get("old", "")), str(body.get("new", "")))
        except StoreError as e:
            return _err(str(e))
        return {"ok": True}

    @app.post("/api/delete-account")
    async def delete_account(request: Request):
        user, err = api_user(request)
        if err:
            return err
        body = await json_body(request)
        if str(body.get("confirm", "")).strip().lower() != user.email:
            return _err("Type your email to confirm.")
        await asyncio.to_thread(store.delete_account, user.id)
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(SESSION_COOKIE)
        return resp

    # ------------------------------------------------------------------ API: notes
    @app.get("/api/notes")
    def list_notes(request: Request, q: str = ""):
        user, err = api_user(request)
        if err:
            return err
        return {"notes": store.notes(user.id, q[:100]), "usage": store.usage_summary(user)}

    @app.post("/api/notes")
    async def start_recording(request: Request):
        """Start a live recording. The browser then sends the audio in numbered pieces."""
        user, err = api_user(request)
        if err:
            return err
        body = await json_body(request)
        try:
            nid = await asyncio.to_thread(
                store.create_note,
                user,
                "record",
                body.get("consent") is True,
                str(body.get("language") or ""),
                str(body.get("title") or ""),
                body.get("keep_audio") is True,
            )
        except quota.OverLimit as e:
            return _err(LIMIT_TEXT.get(e.what, "Try again later."), 429, retry_after=e.retry_after)
        except StoreError as e:
            return _err(str(e))
        return {"id": nid, "next_seq": 0, "chunk_bytes": MAX_CHUNK_BYTES}

    @app.put("/api/notes/{note_id}/chunks/{seq}")
    async def add_chunk(request: Request, note_id: str, seq: int):
        user, err = api_user(request)
        if err:
            return err
        data = await read_capped(request, MAX_CHUNK_BYTES)
        if data is None:
            return _err("That piece of the recording is too big.", 413)
        try:
            nxt = await asyncio.to_thread(store.append_chunk, user.id, note_id, seq, data)
        except NotFound:
            return _err("Not found.", 404)
        except OutOfOrder as e:
            return _err("A piece of the recording is missing.", 409, next_seq=e.expected)
        except StoreError as e:
            return _err(str(e), 409)
        return {"next_seq": nxt}

    @app.post("/api/notes/{note_id}/finish")
    async def finish(request: Request, note_id: str):
        user, err = api_user(request)
        if err:
            return err
        try:
            await asyncio.to_thread(store.finish_recording, user.id, note_id)
        except NotFound:
            return _err("Not found.", 404)
        except StoreError as e:
            return _err(str(e))
        return {"ok": True}

    @app.post("/api/notes/upload")
    async def upload(request: Request):
        """Upload a finished recording (any audio or video file ffmpeg can read)."""
        user, err = api_user(request)
        if err:
            return err
        cap = settings.limits.max_upload_mb * 1024 * 1024
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > cap + 1024 * 1024:
            return _err(f"Files can be up to {settings.limits.max_upload_mb} MB.", 413)
        form = await request.form(max_files=1, max_fields=10)
        try:
            if not _truthy(form.get("consent")):
                return _err("Confirm that everyone in the recording knew and agreed to it being recorded.")
            file = form.get("file")
            if file is None or isinstance(file, str):
                return _err("Choose an audio file.")
            fd, name = tempfile.mkstemp(dir=tmp_dir)
            tmp = Path(name)
            size = 0
            with open(fd, "wb") as out:
                while part := await file.read(1024 * 1024):
                    size += len(part)
                    if size > cap:
                        break
                    out.write(part)
            try:
                if size > cap:
                    return _err(f"Files can be up to {settings.limits.max_upload_mb} MB.", 413)
                if size == 0:
                    return _err("The file is empty.")
                try:
                    found = await asyncio.to_thread(audio.probe, tmp)
                except audio.AudioError:
                    return _err("This file doesn't contain audio that can be read.")
                if found["duration"] and found["duration"] < 0.5:
                    return _err("The recording is empty or shorter than a second.")
                title = str(form.get("title") or "") or Path(file.filename or "").stem
                nid = await asyncio.to_thread(
                    store.create_note,
                    user,
                    "upload",
                    True,
                    str(form.get("language") or ""),
                    title,
                    _truthy(form.get("keep_audio")),
                )
                await asyncio.to_thread(store.save_upload, user.id, nid, tmp, size)
            finally:
                tmp.unlink(missing_ok=True)
        except quota.OverLimit as e:
            return _err(LIMIT_TEXT.get(e.what, "Try again later."), 429, retry_after=e.retry_after)
        except StoreError as e:
            return _err(str(e))
        finally:
            await form.close()
        return {"id": nid}

    @app.get("/api/notes/{note_id}")
    def get_note(request: Request, note_id: str):
        user, err = api_user(request)
        if err:
            return err
        try:
            return store.note(user.id, note_id)
        except NotFound:
            return _err("Not found.", 404)

    @app.patch("/api/notes/{note_id}")
    async def edit_note(request: Request, note_id: str):
        user, err = api_user(request)
        if err:
            return err
        body = await json_body(request)
        try:
            if "title" in body:
                store.rename(user.id, note_id, str(body.get("title") or ""))
            if "keep_audio" in body:
                await asyncio.to_thread(store.set_keep_audio, user.id, note_id, body.get("keep_audio") is True)
        except NotFound:
            return _err("Not found.", 404)
        except StoreError as e:
            return _err(str(e))
        return {"ok": True}

    @app.delete("/api/notes/{note_id}")
    async def delete_note(request: Request, note_id: str):
        user, err = api_user(request)
        if err:
            return err
        try:
            await asyncio.to_thread(store.delete_note, user.id, note_id)
        except NotFound:
            return _err("Not found.", 404)
        return {"ok": True}

    @app.post("/api/notes/{note_id}/retry")
    async def retry(request: Request, note_id: str):
        user, err = api_user(request)
        if err:
            return err
        body = await json_body(request)
        try:
            await asyncio.to_thread(store.retry, user.id, note_id, body.get("summary_only") is True)
        except NotFound:
            return _err("Not found.", 404)
        except StoreError as e:
            return _err(str(e))
        return {"ok": True}

    @app.get("/api/notes/{note_id}/audio")
    def note_audio(request: Request, note_id: str):
        user, err = api_user(request)
        if err:
            return err
        try:
            path = store.audio_path(user.id, note_id)
        except NotFound:
            return _err("Not found.", 404)
        return FileResponse(path, media_type="audio/ogg", headers={"Cache-Control": "private, max-age=600"})

    @app.get("/api/notes/{note_id}/export/{fmt}")
    def export_note(request: Request, note_id: str, fmt: str):
        user, err = api_user(request)
        if err:
            return err
        if fmt not in export.FORMATS:
            return _err("Unknown format.", 404)
        try:
            note = store.note(user.id, note_id)
        except NotFound:
            return _err("Not found.", 404)
        if note["status"] != "done":
            return _err("This note isn't finished yet.", 409)
        name = export.filename(note, fmt)
        ascii_name = name.encode("ascii", "ignore").decode() or f"note.{fmt}"
        return Response(
            export.render(note, fmt),
            media_type=export.FORMATS[fmt],
            headers={"Content-Disposition": f'attachment; filename="{ascii_name}"'},
        )

    # ------------------------------------------------------------------ admin
    @app.get("/admin", response_class=HTMLResponse)
    def admin(request: Request, q: str = ""):
        sess = current(request)
        if not sess or not sess[0].is_admin:
            return go("/")
        disk = shutil.disk_usage(settings.data_dir)
        return render(
            request,
            "admin.html",
            users=store.admin_users(q),
            q=q,
            stats=store.stats(),
            providers=store.provider_usage(),
            limits=settings.limits,
            disk_free_gb=round(disk.free / 1e9, 1),
        )

    @app.post("/admin/users/{uid}")
    async def admin_user(request: Request, uid: int):
        sess = current(request)
        if not sess or not sess[0].is_admin:
            return go("/")
        try:
            data = await form_checked(request)
        except StoreError:
            return go("/admin")
        if data.get("action") == "disable" and uid != sess[0].id:
            store.set_user(uid, disabled=True)
        elif data.get("action") == "enable":
            store.set_user(uid, disabled=False)
        elif data.get("action") == "limit" and data.get("daily_minutes", "").isdigit():
            store.set_user(uid, daily_minutes=int(data["daily_minutes"]))
        return go("/admin")

    @app.post("/admin/maintenance")
    def maintenance(request: Request):
        if not bearer_ok(request):
            return _err("Unauthorized.", 401)
        return store.maintenance()

    @app.get("/metrics")
    def metrics(request: Request):
        if not bearer_ok(request):
            return _err("Unauthorized.", 401)
        lines = [f"minutes_{name} {value}" for name, value in store.stats().items()]
        for name, u in store.provider_usage().items():
            lines.append(f'minutes_provider_requests_24h{{provider="{name}"}} {u["day"]}')
            lines.append(f'minutes_provider_cap_24h{{provider="{name}"}} {u["per_day"]}')
        return PlainTextResponse("\n".join(lines) + "\n")

    return app
