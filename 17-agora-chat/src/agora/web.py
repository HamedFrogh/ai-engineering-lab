"""The website: sign-in pages, the chat app, a JSON + streaming API behind it, and an admin page."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import re
from importlib import resources
from typing import Any

import httpx
from fastapi import FastAPI, Request, UploadFile
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import files as filemod
from . import quota
from .catalog import AUTO, Catalog
from .chat import ChatService
from .config import Settings
from .security import new_token
from .store import NotFound, Store, StoreError

log = logging.getLogger("agora.web")
SESSION_COOKIE = "agora_session"
ANON_CSRF_COOKIE = "agora_csrf"
LIMIT_TEXT = {
    "messages": "You're sending messages faster than this site allows. Wait a moment and try again.",
    "tokens": "You've used today's share of the free models. It comes back over the next 24 hours.",
    "uploads": "You've attached a lot of files today. Try again tomorrow.",
}


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return (fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "-"))[:64]


def _err(message: str, status: int = 400, **extra) -> JSONResponse:
    return JSONResponse({"error": message, **extra}, status_code=status)


class EventStream(Response):
    """Server-sent events from an async generator of dicts.

    The answer runs in its own task while another task listens for the browser going away (Stop, closed tab,
    lost connection). When that happens the answer task is cancelled at once, so the partial answer is saved
    as "stopped" and the provider stream is closed, instead of waiting for garbage collection to notice.
    """

    media_type = "text/event-stream"

    def __init__(self, events):
        super().__init__(status_code=200, headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        self.raw_headers = [(k, v) for k, v in self.raw_headers if k != b"content-length"]
        self.events = events

    async def __call__(self, scope, receive, send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": self.raw_headers})

        async def pump():
            try:
                async for ev in self.events:
                    data = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode()
                    await send({"type": "http.response.body", "body": data, "more_body": True})
                await send({"type": "http.response.body", "body": b"", "more_body": False})
            finally:
                with contextlib.suppress(Exception):
                    await self.events.aclose()

        async def listen():
            while (await receive())["type"] != "http.disconnect":
                pass

        pump_task = asyncio.create_task(pump())
        listen_task = asyncio.create_task(listen())
        try:
            await asyncio.wait({pump_task, listen_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (listen_task, pump_task):
                if not task.done():
                    task.cancel()
            for task in (pump_task, listen_task):
                with contextlib.suppress(BaseException):
                    await task


def create_app(
    settings: Settings | None = None,
    store: Store | None = None,
    client: httpx.AsyncClient | None = None,
    catalog: Catalog | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    store = store or Store(settings)
    own_client = client is None
    client = client or httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))
    catalog = catalog or Catalog(settings, client)
    chat = ChatService(store, catalog)
    templates = Jinja2Templates(directory=str(resources.files("agora").joinpath("templates")))
    templates.env.globals.update(site=settings.site_name)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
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
        if own_client:
            await client.aclose()

    app = FastAPI(title=settings.site_name, docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.store = store
    app.state.catalog = catalog
    app.mount("/static", StaticFiles(directory=str(resources.files("agora").joinpath("static"))), name="static")

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
            "connect-src 'self'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "DENY"
        if request.url.path.startswith(("/api", "/admin")) or request.url.path == "/":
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

    # ------------------------------------------------------------------ pages
    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request):
        sess = current(request)
        if not sess:
            return go("/login")
        return render(request, "app.html")

    @app.get("/privacy", response_class=HTMLResponse)
    def privacy(request: Request):
        return render(request, "privacy.html")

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
        resp = go("/")
        resp.set_cookie(
            SESSION_COOKIE, token, httponly=True, samesite="lax", secure=settings.secure_cookies, max_age=30 * 86400
        )
        return resp

    @app.get("/signup", response_class=HTMLResponse)
    def signup_page(request: Request):
        return render(request, "signup.html", form={}, invite=bool(settings.invite_code), open=settings.open_signup)

    @app.post("/signup")
    async def signup(request: Request):
        try:
            data = await form_checked(request)
            if data.get("accept") != "1":
                raise StoreError("Please read and accept the privacy note.")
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
        resp = go("/")
        resp.set_cookie(
            SESSION_COOKIE, token, httponly=True, samesite="lax", secure=settings.secure_cookies, max_age=30 * 86400
        )
        return resp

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

    # ------------------------------------------------------------------ API
    @app.get("/api/me")
    def me(request: Request):
        user, err = api_user(request)
        if err:
            return err
        return {"email": user.email, "is_admin": user.is_admin, "usage": store.usage_summary(user)}

    @app.get("/api/models")
    async def models(request: Request):
        _, err = api_user(request)
        if err:
            return err
        found = await catalog.models()
        real = [m for m in found if m.provider != "demo"]
        return {
            "default": AUTO if real else (found[0].id if found else None),
            "models": (
                [
                    {
                        "id": AUTO,
                        "label": "Auto (best free model available)",
                        "vision": any(m.vision for m in real),
                        "provider": "auto",
                    }
                ]
                if real
                else []
            )
            + [{"id": m.id, "label": m.label, "vision": m.vision, "provider": m.provider} for m in found],
        }

    @app.get("/api/conversations")
    def list_conversations(request: Request, q: str = ""):
        user, err = api_user(request)
        if err:
            return err
        return {"conversations": store.conversations(user.id, q[:100])}

    @app.get("/api/conversations/{cid}")
    def get_conversation(request: Request, cid: str):
        user, err = api_user(request)
        if err:
            return err
        try:
            return store.conversation(user.id, cid)
        except NotFound:
            return _err("Not found.", 404)

    @app.patch("/api/conversations/{cid}")
    async def rename(request: Request, cid: str):
        user, err = api_user(request)
        if err:
            return err
        try:
            body = await json_body(request)
            store.rename(user.id, cid, str(body.get("title", "")))
        except NotFound:
            return _err("Not found.", 404)
        except (StoreError, ValueError, AttributeError) as e:
            return _err(str(e) or "Send a title.")
        return {"ok": True}

    @app.delete("/api/conversations/{cid}")
    def delete_conversation(request: Request, cid: str):
        user, err = api_user(request)
        if err:
            return err
        try:
            store.delete_conversation(user.id, cid)
        except NotFound:
            return _err("Not found.", 404)
        return {"ok": True}

    @app.get("/api/conversations/{cid}/export")
    def export(request: Request, cid: str):
        user, err = api_user(request)
        if err:
            return err
        try:
            title, md = store.export_markdown(user.id, cid)
        except NotFound:
            return _err("Not found.", 404)
        name = re.sub(r"[^A-Za-z0-9 _-]+", "", title).strip()[:60] or "chat"
        return PlainTextResponse(
            md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{name}.md"'},
        )

    @app.post("/api/uploads")
    async def upload(request: Request, file: UploadFile):
        user, err = api_user(request)
        if err:
            return err
        max_bytes = settings.max_upload_mb * 1024 * 1024
        data = await file.read(max_bytes + 1)
        try:
            parsed = await asyncio.to_thread(
                filemod.parse, file.filename or "file", data, max_bytes, settings.max_file_chars
            )
            aid = await asyncio.to_thread(
                store.add_attachment, user, file.filename or "file", parsed.kind, parsed.mime, parsed.data, parsed.text
            )
        except filemod.UploadError as e:
            return _err(str(e))
        except quota.OverLimit as e:
            return _err(LIMIT_TEXT["uploads"], 429, retry_after=e.retry_after)
        return {"id": aid, "name": file.filename, "kind": parsed.kind, "truncated": parsed.truncated}

    @app.get("/api/uploads/{aid}")
    def get_upload(request: Request, aid: str):
        user, err = api_user(request)
        if err:
            return err
        try:
            row = store.attachment(user.id, aid)
        except NotFound:
            return _err("Not found.", 404)
        if row.kind == "image":
            return Response(row.data, media_type=row.mime, headers={"Cache-Control": "private, max-age=3600"})
        return PlainTextResponse(row.text or "")

    @app.post("/api/chat")
    async def send(request: Request):
        user, err = api_user(request)
        if err:
            return err
        try:
            body = await json_body(request)
            prep = await chat.prepare(
                user,
                body.get("conversation_id") or None,
                str(body.get("text") or ""),
                [str(a) for a in (body.get("attachments") or [])],
                body.get("model") or AUTO,
                str(body.get("action") or "send"),
            )
        except NotFound:
            return _err("Not found.", 404)
        except quota.OverLimit as e:
            return _err(LIMIT_TEXT.get(e.what, "Slow down a little."), 429, retry_after=e.retry_after)
        except StoreError as e:
            return _err(str(e))
        except (ValueError, AttributeError):
            return _err("Bad request.")

        return EventStream(chat.run(prep))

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

    # ------------------------------------------------------------------ admin
    @app.get("/admin", response_class=HTMLResponse)
    def admin(request: Request, q: str = ""):
        sess = current(request)
        if not sess or not sess[0].is_admin:
            return go("/")
        return render(
            request,
            "admin.html",
            users=store.admin_users(q),
            q=q,
            stats=store.stats(),
            providers=store.provider_usage(),
            limits=settings.limits,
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
        elif data.get("action") == "limit" and data.get("daily_messages", "").isdigit():
            store.set_user(uid, daily_messages=int(data["daily_messages"]))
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
        lines = []
        for name, value in store.stats().items():
            lines.append(f"agora_{name} {value}")
        for name, u in store.provider_usage().items():
            lines.append(f'agora_provider_requests_24h{{provider="{name}"}} {u["day"]}')
            lines.append(f'agora_provider_cap_24h{{provider="{name}"}} {u["per_day"]}')
        return PlainTextResponse("\n".join(lines) + "\n")

    return app
