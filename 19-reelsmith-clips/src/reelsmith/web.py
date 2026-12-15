"""The website: a landing page with prices, sign-in pages, the app (upload, clip editor, downloads), buying minutes
with a manual payment flow, an account page and an admin page. Workers run inside the same process by default."""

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

from . import media
from .captions import STYLES, chunks
from .config import Settings
from .jobs import Pipeline, Worker
from .security import new_token
from .store import NoMinutes, NotFound, Store, StoreError
from .transcript import Word

log = logging.getLogger("reelsmith.web")
SESSION_COOKIE = "rs_session"
ANON_CSRF_COOKIE = "rs_csrf"
VIDEO_TYPES = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mp3", ".m4a", ".wav"}
CAPTION_TYPES = {".srt", ".vtt"}
LANGUAGES = [
    ("", "Detect automatically"), ("en", "English"), ("ru", "Russian"), ("kk", "Kazakh"), ("fa", "Dari / Persian"),
    ("tr", "Turkish"), ("de", "German"), ("fr", "French"), ("es", "Spanish"),
]  # fmt: skip


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return (fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "-"))[:64]


def _err(message: str, status: int = 400, **extra) -> JSONResponse:
    return JSONResponse({"error": message, **extra}, status_code=status)


def _truthy(value: Any) -> bool:
    return value is True or str(value).lower() in ("1", "true", "yes", "on")


def with_chunks(clip: dict, words: list) -> dict:
    """The clip's caption lines, numbered the way edits are keyed."""
    ws = [Word.from_list(w) for w in words]
    edits = clip.get("edits") or {}
    clip["chunks"] = [
        {"i": i, "start": round(c.start, 3), "end": round(c.end, 3), "text": c.text, "edited": edits.get(str(i))}
        for i, c in enumerate(chunks(ws, clip["start"], clip["end"]))
    ]
    return clip


def money(amount: int, currency: str) -> str:
    return f"{amount:,}".replace(",", " ") + " ₸" if currency == "KZT" else f"${amount}"


def create_app(
    settings: Settings | None = None,
    store: Store | None = None,
    pipeline: Pipeline | None = None,
    workers: int | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    store = store or Store(settings)
    pipeline = pipeline or Pipeline(store)
    pipeline.transcriber  # noqa: B018 - fail at start-up, not on the first upload, if speech isn't set up
    n_workers = settings.workers if workers is None else workers
    templates = Jinja2Templates(directory=str(resources.files("reelsmith").joinpath("templates")))
    templates.env.globals.update(
        site=settings.site_name, settings=settings, money=money, styles=list(STYLES), demo=settings.demo
    )
    tmp_dir = settings.data_dir / "incoming"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        running = [Worker(pipeline).start() for _ in range(n_workers)]
        yield
        for w in running:
            w.stop.set()
        for w in running:
            await asyncio.to_thread(w.join, 5)

    app = FastAPI(title=settings.site_name, docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.store = store
    app.state.pipeline = pipeline
    app.mount("/static", StaticFiles(directory=str(resources.files("reelsmith").joinpath("static"))), name="static")

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; media-src 'self'; style-src 'self'; script-src 'self'; "
            "connect-src 'self'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "DENY"
        if not request.url.path.startswith(("/static", "/media")):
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
        user = sess[0] if sess else None
        ctx.setdefault("user", user)
        ctx.setdefault("balance", store.balance(user.id) // 60 if user else 0)
        ctx["csrf"] = sess[1] if sess else anon_csrf(request)
        resp = templates.TemplateResponse(request, name, ctx, status_code=status_code)
        new = getattr(request.state, "new_anon_csrf", None)
        if new:
            resp.set_cookie(ANON_CSRF_COOKIE, new, httponly=True, samesite="lax", secure=settings.secure_cookies)
        return resp

    async def form_checked(request: Request) -> dict[str, str]:
        form = await request.form()
        sent = str(form.get("csrf") or "")
        sess = current(request)
        expected = sess[1] if sess else request.cookies.get(ANON_CSRF_COOKIE, "")
        if not expected or not hmac.compare_digest(sent, expected):
            raise StoreError("This page was open too long. Refresh it and try again.")
        return {k: str(form.get(k) or "") for k in form}

    def api_user(request: Request):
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

    def page_user(request: Request):
        sess = current(request)
        return sess[0] if sess else None

    # ------------------------------------------------------------------ public pages
    @app.get("/healthz")
    def healthz():
        return {"ok": True, "ffmpeg": media.available()}

    @app.get("/", response_class=HTMLResponse)
    def landing(request: Request):
        return render(request, "landing.html", packs=settings.packs)

    @app.get("/pricing", response_class=HTMLResponse)
    def pricing(request: Request):
        return render(request, "pricing.html", packs=settings.packs, error=request.query_params.get("error"))

    @app.get("/privacy", response_class=HTMLResponse)
    def privacy(request: Request):
        return render(request, "privacy.html")

    @app.get("/terms", response_class=HTMLResponse)
    def terms(request: Request):
        return render(request, "terms.html")

    @app.get("/login", response_class=HTMLResponse)
    def login_page(request: Request):
        if current(request):
            return go("/app")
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
        return signed_in(go("/app"), token)

    @app.get("/signup", response_class=HTMLResponse)
    def signup_page(request: Request):
        if current(request):
            return go("/app")
        return render(request, "signup.html", form={})

    @app.post("/signup")
    async def signup(request: Request):
        try:
            data = await form_checked(request)
            if data.get("accept") != "1":
                raise StoreError("Please read and accept the terms and the privacy note.")
            await asyncio.to_thread(store.signup, data.get("email", ""), data.get("password", ""), _client_ip(request))
            token, _ = await asyncio.to_thread(store.login, data["email"], data["password"], _client_ip(request))
        except StoreError as e:
            form = await request.form()
            return render(request, "signup.html", 400, error=str(e), form={"email": form.get("email", "")})
        return signed_in(go("/app"), token)

    @app.post("/logout")
    async def logout(request: Request):
        try:
            await form_checked(request)
        except StoreError:
            return go("/")
        store.logout(request.cookies.get(SESSION_COOKIE))
        resp = go("/")
        resp.delete_cookie(SESSION_COOKIE)
        return resp

    # ------------------------------------------------------------------ app pages
    @app.get("/app", response_class=HTMLResponse)
    def app_page(request: Request):
        user = page_user(request)
        if not user:
            return go("/login")
        has_sample = bool(settings.sample_dir and (settings.sample_dir / "sample.mp4").exists())
        return render(request, "app.html", languages=LANGUAGES, has_sample=has_sample)

    @app.get("/v/{project_id}", response_class=HTMLResponse)
    def project_page(request: Request, project_id: str):
        user = page_user(request)
        if not user:
            return go("/login")
        try:
            project = store.project(user.id, project_id)
        except NotFound:
            return render(request, "missing.html", 404)
        return render(request, "project.html", project=project)

    @app.get("/account", response_class=HTMLResponse)
    def account(request: Request):
        user = page_user(request)
        if not user:
            return go("/login")
        return render(request, "account.html", history=store.history(user.id), orders=store.orders(user.id),
                      message=request.query_params.get("message"), error=request.query_params.get("error"))  # fmt: skip

    @app.post("/account/password")
    async def account_password(request: Request):
        user = page_user(request)
        if not user:
            return go("/login")
        try:
            data = await form_checked(request)
            await asyncio.to_thread(store.change_password, user.id, data.get("old", ""), data.get("new", ""))
        except StoreError as e:
            return go(f"/account?error={_q(str(e))}")
        resp = go("/login")
        resp.delete_cookie(SESSION_COOKIE)
        return resp

    @app.post("/account/delete")
    async def account_delete(request: Request):
        user = page_user(request)
        if not user:
            return go("/login")
        try:
            data = await form_checked(request)
        except StoreError as e:
            return go(f"/account?error={_q(str(e))}")
        if data.get("confirm", "").strip().lower() != user.email:
            return go(f"/account?error={_q('Type your email to confirm.')}")
        await asyncio.to_thread(store.delete_account, user.id)
        resp = go("/")
        resp.delete_cookie(SESSION_COOKIE)
        return resp

    # ------------------------------------------------------------------ buying minutes
    @app.post("/orders")
    async def new_order(request: Request):
        user = page_user(request)
        if not user:
            return go("/signup")
        try:
            data = await form_checked(request)
            oid = await asyncio.to_thread(store.create_order, user.id, data.get("pack", ""), data.get("method", ""))
        except StoreError as e:
            return go(f"/pricing?error={_q(str(e))}")
        return go(f"/orders/{oid}")

    @app.get("/orders/{order_id}", response_class=HTMLResponse)
    def order_page(request: Request, order_id: str):
        user = page_user(request)
        if not user:
            return go("/login")
        try:
            order = store.order(user.id, order_id)
        except NotFound:
            return render(request, "missing.html", 404)
        how = settings.pay_kaspi if order["method"] == "kaspi" else settings.pay_international
        return render(request, "order.html", order=order, how=how, error=request.query_params.get("error"))

    @app.post("/orders/{order_id}/paid")
    async def order_paid(request: Request, order_id: str):
        user = page_user(request)
        if not user:
            return go("/login")
        try:
            data = await form_checked(request)
            store.claim_paid(user.id, order_id, data.get("note", ""))
        except StoreError as e:
            return go(f"/orders/{order_id}?error={_q(str(e))}")
        return go(f"/orders/{order_id}")

    @app.post("/orders/{order_id}/cancel")
    async def order_cancel(request: Request, order_id: str):
        user = page_user(request)
        if not user:
            return go("/login")
        try:
            await form_checked(request)
            store.cancel_order(user.id, order_id)
        except StoreError as e:
            return go(f"/orders/{order_id}?error={_q(str(e))}")
        return go("/account")

    # ------------------------------------------------------------------ API: videos
    @app.get("/api/projects")
    def list_projects(request: Request):
        user, err = api_user(request)
        if err:
            return err
        return {"projects": store.projects(user.id), "minutes": store.balance(user.id) // 60}

    @app.post("/api/projects")
    async def upload(request: Request):
        user, err = api_user(request)
        if err:
            return err
        cap = settings.max_upload_mb * 1024 * 1024
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > cap + 3 * 1024 * 1024:
            return _err(f"Videos can be up to {settings.max_upload_mb} MB here.", 413)
        form = await request.form(max_files=2, max_fields=10)
        tmp: Path | None = None
        cap_tmp: Path | None = None
        try:
            if not _truthy(form.get("rights")):
                return _err("Confirm that you own this video or have the right to make clips from it.")
            file = form.get("file")
            if file is None or isinstance(file, str) or not file.filename:
                return _err("Choose a video file.")
            suffix = Path(file.filename).suffix.lower()
            if suffix not in VIDEO_TYPES:
                return _err("Upload an MP4, MOV, MKV, WebM or AVI video (or an MP3/M4A/WAV podcast).")
            tmp = await _save(file, tmp_dir, cap, suffix)
            if tmp is None:
                return _err(f"Videos can be up to {settings.max_upload_mb} MB here.", 413)
            if tmp.stat().st_size == 0:
                return _err("The file is empty.")
            capfile = form.get("captions")
            if capfile is not None and not isinstance(capfile, str) and capfile.filename:
                if Path(capfile.filename).suffix.lower() not in CAPTION_TYPES:
                    return _err("Captions must be an .srt or .vtt file.")
                cap_tmp = await _save(capfile, tmp_dir, 3 * 1024 * 1024, ".srt")
                if cap_tmp is None:
                    return _err("The captions file is too big.", 413)
            try:
                info = await asyncio.to_thread(media.probe, tmp)
            except media.MediaError:
                return _err("This file can't be read as a video. Try exporting it again as MP4.")
            if info.duration < 20:
                return _err("This video is shorter than 20 seconds. Upload a longer talk, podcast or webinar.")
            use = str(form.get("use_minutes") or "").strip()
            use_minutes = int(use) if use.isdigit() and int(use) > 0 else None
            title = str(form.get("title") or "").strip() or Path(file.filename).stem.replace("_", " ")
            language = str(form.get("language") or "")
            if language not in {code for code, _ in LANGUAGES}:
                language = ""
            pid = await asyncio.to_thread(
                store.create_project, user.id, title, tmp, suffix, info, use_minutes, cap_tmp, language or None
            )
        except NoMinutes as e:
            return _err(str(e), 402, needed=e.needed, have=e.have)
        except StoreError as e:
            return _err(str(e))
        finally:
            await form.close()
            for p in (tmp, cap_tmp):
                if p is not None:
                    p.unlink(missing_ok=True)
        return {"id": pid}

    @app.post("/api/projects/sample")
    async def sample(request: Request):
        user, err = api_user(request)
        if err:
            return err
        try:
            pid = await asyncio.to_thread(store.create_sample, user.id)
        except StoreError as e:
            return _err(str(e))
        return {"id": pid}

    @app.get("/api/projects/{project_id}")
    def get_project(request: Request, project_id: str, words: int = 0):
        user, err = api_user(request)
        if err:
            return err
        try:
            project = store.project(user.id, project_id, with_words=bool(words))
        except NotFound:
            return _err("Not found.", 404)
        if words:
            for c in project["clips"]:
                with_chunks(c, project["words"])
        return project

    @app.patch("/api/projects/{project_id}")
    async def rename(request: Request, project_id: str):
        user, err = api_user(request)
        if err:
            return err
        body = await json_body(request)
        try:
            store.rename(user.id, project_id, str(body.get("title") or ""))
        except NotFound:
            return _err("Not found.", 404)
        except StoreError as e:
            return _err(str(e))
        return {"ok": True}

    @app.delete("/api/projects/{project_id}")
    async def delete_project(request: Request, project_id: str):
        user, err = api_user(request)
        if err:
            return err
        try:
            await asyncio.to_thread(store.delete_project, user.id, project_id)
        except NotFound:
            return _err("Not found.", 404)
        return {"ok": True}

    @app.post("/api/projects/{project_id}/retry")
    async def retry(request: Request, project_id: str):
        user, err = api_user(request)
        if err:
            return err
        try:
            await asyncio.to_thread(store.retry, user.id, project_id)
        except NotFound:
            return _err("Not found.", 404)
        except StoreError as e:
            return _err(str(e))
        return {"ok": True}

    # ------------------------------------------------------------------ API: clips
    @app.patch("/api/clips/{clip_id}")
    async def edit_clip(request: Request, clip_id: str):
        user, err = api_user(request)
        if err:
            return err
        body = await json_body(request)
        try:
            clip = await asyncio.to_thread(store.update_clip, user.id, clip_id, body)
            pid = store.clip(user.id, clip_id)["project_id"]
            return with_chunks(clip, store.words(user.id, pid))
        except NotFound:
            return _err("Not found.", 404)
        except (StoreError, ValueError, TypeError) as e:
            return _err(str(e) if isinstance(e, StoreError) else "Those changes couldn't be read.")

    @app.post("/api/clips/{clip_id}/render")
    async def render_clip(request: Request, clip_id: str):
        user, err = api_user(request)
        if err:
            return err
        try:
            await asyncio.to_thread(store.queue_render, user.id, clip_id)
        except NotFound:
            return _err("Not found.", 404)
        except StoreError as e:
            return _err(str(e))
        return {"ok": True}

    # ------------------------------------------------------------------ media (owner only)
    @app.get("/media/v/{project_id}")
    def source_media(request: Request, project_id: str):
        user, err = api_user(request)
        if err:
            return err
        try:
            path = store.source_path(user.id, project_id)
        except NotFound:
            return _err("Not found.", 404)
        return FileResponse(path, headers={"Cache-Control": "private, max-age=600"})

    @app.get("/media/c/{clip_id}/{kind}")
    def clip_media(request: Request, clip_id: str, kind: str, download: int = 0):
        user, err = api_user(request)
        if err:
            return err
        if kind not in ("video", "thumb", "srt"):
            return _err("Not found.", 404)
        try:
            path = store.clip_file(user.id, clip_id, kind)
            clip = store.clip(user.id, clip_id)
        except NotFound:
            return _err("Not found.", 404)
        headers = {"Cache-Control": "private, max-age=600"}
        if download:
            stem = "".join(ch if ch.isalnum() or ch in "-_ " else "" for ch in (clip["title"] or "clip"))[:60]
            stem = (stem.strip().replace(" ", "-") or "clip").encode("ascii", "ignore").decode() or "clip"
            headers["Content-Disposition"] = f'attachment; filename="{stem}{path.suffix}"'
        types = {"video": "video/mp4", "thumb": "image/jpeg", "srt": "text/plain; charset=utf-8"}
        return FileResponse(path, media_type=types[kind], headers=headers)

    # ------------------------------------------------------------------ admin
    def admin_user(request: Request):
        sess = current(request)
        return sess[0] if sess and sess[0].is_admin else None

    @app.get("/admin", response_class=HTMLResponse)
    def admin(request: Request, q: str = ""):
        if not admin_user(request):
            return go("/app")
        disk = shutil.disk_usage(settings.data_dir)
        return render(request, "admin.html", stats=store.stats(), orders=store.admin_orders(),
                      users=store.admin_users(q), q=q, disk_free_gb=round(disk.free / 1e9, 1),
                      message=request.query_params.get("message"))  # fmt: skip

    @app.post("/admin/orders/{order_id}")
    async def admin_order(request: Request, order_id: str):
        admin = admin_user(request)
        if not admin:
            return go("/app")
        try:
            data = await form_checked(request)
            if data.get("action") == "approve":
                added = store.approve(admin.id, order_id, data.get("note", ""))
                msg = "Approved: the minutes were added." if added else "This order was already approved."
            elif data.get("action") == "reject":
                store.reject(admin.id, order_id, data.get("note", ""))
                msg = "Rejected."
            else:
                msg = "Nothing changed."
        except StoreError as e:
            msg = str(e)
        return go(f"/admin?message={_q(msg)}")

    @app.post("/admin/users/{uid}")
    async def admin_users(request: Request, uid: int):
        admin = admin_user(request)
        if not admin:
            return go("/app")
        try:
            data = await form_checked(request)
            action = data.get("action")
            if action == "grant":
                store.grant(admin.id, uid, int(data.get("minutes") or 0), data.get("note", ""))
                msg = "Minutes changed."
            elif action == "disable" and uid != admin.id:
                store.set_disabled(uid, True)
                msg = "Account switched off."
            elif action == "enable":
                store.set_disabled(uid, False)
                msg = "Account switched on."
            else:
                msg = "Nothing changed."
        except (StoreError, ValueError) as e:
            msg = str(e) if isinstance(e, StoreError) else "Enter a whole number of minutes."
        return go(f"/admin?message={_q(msg)}")

    @app.post("/admin/maintenance")
    def maintenance(request: Request):
        if not bearer_ok(request):
            return _err("Unauthorized.", 401)
        return store.maintenance()

    @app.get("/metrics")
    def metrics(request: Request):
        if not bearer_ok(request):
            return _err("Unauthorized.", 401)
        lines = []
        for name, value in store.stats().items():
            if isinstance(value, dict):
                lines += [f'reelsmith_{name}{{currency="{k}"}} {v}' for k, v in value.items()]
            else:
                lines.append(f"reelsmith_{name} {value}")
        return PlainTextResponse("\n".join(lines) + "\n")

    @app.exception_handler(404)
    async def not_found(request: Request, _exc):
        if request.url.path.startswith(("/api", "/media")):
            return _err("Not found.", 404)
        return render(request, "missing.html", 404)

    return app


def _q(text: str) -> str:
    from urllib.parse import quote

    return quote(text[:300])


async def _save(upload, folder: Path, cap: int, suffix: str) -> Path | None:
    """Write an upload to a temporary file, stopping at cap. Returns None if it was too big."""
    fd, name = tempfile.mkstemp(dir=folder, suffix=suffix)
    path = Path(name)
    size = 0
    with open(fd, "wb") as out:
        while part := await upload.read(1024 * 1024):
            size += len(part)
            if size > cap:
                break
            out.write(part)
    if size > cap:
        path.unlink(missing_ok=True)
        return None
    return path
