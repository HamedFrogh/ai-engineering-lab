"""The website: server-rendered pages, small JSON endpoints for chat, and the admin screens."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
from datetime import date, datetime
from importlib import resources
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import clock, rules
from .config import Settings, from_env
from .core import REPORT_REASONS, Quad, QuadError, RateLimited
from .security import new_token

log = logging.getLogger("quad.web")

SESSION_COOKIE = "quad_session"
ANON_CSRF_COOKIE = "quad_csrf"
LIMIT_TEXT = {
    "like": "You've used today's likes. They come back within 24 hours.",
    "pass": "That's a lot of browsing for one day. Try again tomorrow.",
    "browse": "You've refreshed a lot this hour. Try again a bit later.",
    "message": "You're sending messages very fast. Wait a moment and try again.",
    "report": "You've sent a lot of reports today. Our team is looking at them.",
    "signup": "Too many sign-ups from this network. Try again in an hour.",
    "login": "Too many tries. Wait 15 minutes and try again.",
    "code": "We've sent several codes already. Check your inbox and spam folder, or try again in an hour.",
    "upload": "You've uploaded several photos today. Try again tomorrow.",
}
MODE_LABEL = {"friends": "Friends", "study": "Study buddies", "dating": "Dating"}


def _client_ip(request: Request) -> str:
    # Render and most hosts put the real client first in X-Forwarded-For.
    fwd = request.headers.get("x-forwarded-for", "")
    return (fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "-"))[:64]


def create_app(settings: Settings | None = None, quad: Quad | None = None) -> FastAPI:
    settings = settings or from_env()
    quad = quad or Quad(settings)
    templates = Jinja2Templates(directory=str(resources.files("quad").joinpath("templates")))
    templates.env.globals.update(site=settings.site_name, contact=settings.contact_email, modes=MODE_LABEL)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        async def housekeeping():
            while True:
                try:
                    await asyncio.to_thread(quad.maintenance)
                except Exception:  # keep the site up if a cleanup run fails
                    log.exception("maintenance failed")
                await asyncio.sleep(3600)

        task = asyncio.create_task(housekeeping())
        yield
        task.cancel()

    app = FastAPI(title=settings.site_name, docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.quad = quad
    app.mount("/static", StaticFiles(directory=str(resources.files("quad").joinpath("static"))), name="static")

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
            "frame-ancestors 'none'; form-action 'self'; base-uri 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "DENY"
        if request.url.path.startswith(("/admin", "/chat", "/api")):
            response.headers["Cache-Control"] = "no-store"
        return response

    # ------------------------------------------------------------------ session and CSRF helpers
    def current(request: Request) -> tuple[int, str] | None:
        return quad.session(request.cookies.get(SESSION_COOKIE))

    def csrf_for(request: Request) -> str:
        sess = current(request)
        if sess:
            return sess[1]
        token = request.cookies.get(ANON_CSRF_COOKIE)
        if not token:
            token = new_token()
            request.state.new_anon_csrf = token
        return token

    async def form_checked(request: Request) -> dict[str, Any]:
        form = await request.form()
        data = {k: form.get(k) for k in form}
        data["_files"] = {k: v for k, v in form.items() if hasattr(v, "read")}
        sent = str(form.get("csrf") or request.headers.get("x-csrf-token") or "")
        sess = current(request)
        expected = sess[1] if sess else request.cookies.get(ANON_CSRF_COOKIE, "")
        if not expected or not hmac.compare_digest(sent, expected):
            raise QuadError("This page was open too long. Go back, refresh it and try again.")
        return data

    def render(request: Request, name: str, status_code: int = 200, **ctx) -> HTMLResponse:
        sess = current(request)
        ctx.setdefault("user_id", sess[0] if sess else None)
        ctx.setdefault("is_admin", bool(sess) and quad_is_admin(sess[0]))
        ctx.setdefault("demo", settings.demo_mode)
        ctx.setdefault("demo_code", None)
        ctx["csrf"] = csrf_for(request)
        resp = templates.TemplateResponse(request, name, ctx, status_code=status_code)
        new = getattr(request.state, "new_anon_csrf", None)
        if new:
            resp.set_cookie(
                ANON_CSRF_COOKIE, new, httponly=True, samesite="lax", secure=settings.secure_cookies, max_age=86400
            )
        return resp

    def quad_is_admin(user_id: int) -> bool:
        with quad.engine.connect() as conn:
            return quad.is_admin(conn, user_id)

    def go(path: str) -> RedirectResponse:
        return RedirectResponse(path, status_code=303)

    def login_cookie(resp: Response, token: str) -> Response:
        resp.set_cookie(
            SESSION_COOKIE,
            token,
            httponly=True,
            samesite="lax",
            secure=settings.secure_cookies,
            max_age=60 * 60 * 24 * 30,
        )
        return resp

    def gate(request: Request, need_verified: bool = True, need_profile: bool = True):
        """Returns (user id, None) when the user may continue, or (None, redirect)."""
        sess = current(request)
        if not sess:
            return None, go("/login")
        uid = sess[0]
        st = quad.status(uid)
        if need_verified and not st.verified:
            return None, go("/verify-id")
        if need_profile and not st.has_profile:
            return None, go("/profile")
        return uid, None

    @app.exception_handler(QuadError)
    async def on_quad_error(request: Request, exc: QuadError):
        if request.url.path.startswith("/api/"):
            return JSONResponse({"error": str(exc)}, status_code=400)
        return render(request, "message.html", status_code=400, title="Something's not right", text=str(exc))

    @app.exception_handler(RateLimited)
    async def on_limited(request: Request, exc: RateLimited):
        text = LIMIT_TEXT.get(exc.what, "Slow down a little and try again.")
        if request.url.path.startswith("/api/"):
            return JSONResponse({"error": text}, status_code=429)
        return render(request, "message.html", status_code=429, title="Slow down a little", text=text)

    # ------------------------------------------------------------------ public pages
    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        if settings.demo_mode:
            unis = [u for u in settings.universities if u.demo_only]
        else:
            unis = [u for u in settings.universities if settings.dev_mode or not u.demo_only]
        return render(request, "index.html", universities=unis)

    @app.get("/privacy", response_class=HTMLResponse)
    def privacy(request: Request):
        return render(request, "privacy.html")

    @app.get("/terms", response_class=HTMLResponse)
    def terms(request: Request):
        return render(request, "terms.html")

    @app.get("/safety", response_class=HTMLResponse)
    def safety(request: Request):
        return render(request, "safety.html")

    def demo_code(email: str) -> str | None:
        return quad.mailer.code_in_newest(email.strip().lower()) if settings.demo_mode else None

    # ------------------------------------------------------------------ accounts
    @app.get("/signup", response_class=HTMLResponse)
    def signup_page(request: Request):
        return render(request, "signup.html", error=None, form={})

    @app.post("/signup")
    async def signup(request: Request):
        form = await form_checked(request)
        if not form.get("accept"):
            return render(request, "signup.html", 400, error="Please read and accept the terms.", form=form)
        try:
            birth = date.fromisoformat(str(form.get("birth_date") or ""))
        except ValueError:
            return render(request, "signup.html", 400, error="Add your date of birth.", form=form)
        try:
            quad.signup(str(form.get("email") or ""), str(form.get("password") or ""), birth, _client_ip(request))
        except QuadError as exc:
            return render(request, "signup.html", 400, error=str(exc), form=form)
        email = str(form.get("email") or "").strip().lower()
        return render(request, "verify_email.html", email=email, error=None, demo_code=demo_code(email))

    @app.get("/verify-email", response_class=HTMLResponse)
    def verify_email_page(request: Request, email: str = ""):
        return render(request, "verify_email.html", email=email, error=None)

    @app.post("/verify-email")
    async def verify_email(request: Request):
        form = await form_checked(request)
        email = str(form.get("email") or "")
        if form.get("resend"):
            quad.resend_code(email)
            return render(
                request,
                "verify_email.html",
                email=email,
                error=None,
                info="If that address needs a code, a new one is on its way.",
                demo_code=demo_code(email),
            )
        try:
            uid = quad.verify_email(email, str(form.get("code") or ""))
        except QuadError as exc:
            return render(request, "verify_email.html", 400, email=email, error=str(exc))
        with quad.engine.begin() as conn:
            token = quad._new_session(conn, uid)
        return login_cookie(go("/verify-id"), token)

    @app.get("/login", response_class=HTMLResponse)
    def login_page(request: Request):
        return render(request, "login.html", error=None, email="")

    @app.post("/login")
    async def login(request: Request):
        form = await form_checked(request)
        email = str(form.get("email") or "")
        try:
            token, _uid = quad.login(email, str(form.get("password") or ""), _client_ip(request))
        except QuadError as exc:
            if "Confirm your email" in str(exc):
                return render(request, "verify_email.html", 400, email=email.strip().lower(), error=str(exc))
            return render(request, "login.html", 400, error=str(exc), email=email)
        return login_cookie(go("/home"), token)

    @app.post("/logout")
    async def logout(request: Request):
        await form_checked(request)
        token = request.cookies.get(SESSION_COOKIE)
        if token:
            quad.logout(token)
        resp = go("/")
        resp.delete_cookie(SESSION_COOKIE)
        return resp

    @app.get("/forgot", response_class=HTMLResponse)
    def forgot_page(request: Request):
        return render(request, "forgot.html", stage="ask", email="", error=None)

    @app.post("/forgot")
    async def forgot(request: Request):
        form = await form_checked(request)
        email = str(form.get("email") or "").strip().lower()
        if form.get("code"):
            try:
                quad.reset_password(email, str(form.get("code")), str(form.get("password") or ""))
            except QuadError as exc:
                return render(request, "forgot.html", 400, stage="reset", email=email, error=str(exc))
            return render(
                request,
                "message.html",
                title="Password changed",
                text="Log in with your new password.",
                link=("/login", "Log in"),
            )
        quad.request_reset(email)
        return render(request, "forgot.html", stage="reset", email=email, error=None)

    # ------------------------------------------------------------------ verification and profile
    @app.get("/home")
    def home(request: Request):
        uid, redirect = gate(request)
        if redirect:
            return redirect
        return go("/discover?mode=" + _first_mode(uid))

    def _first_mode(uid: int) -> str:
        prof = quad.get_profile(uid) or {}
        for mode in rules.MODES:
            if prof.get(f"{mode}_on"):
                return mode
        return "friends"

    @app.get("/verify-id", response_class=HTMLResponse)
    def verify_id_page(request: Request):
        sess = current(request)
        if not sess:
            return go("/login")
        st = quad.status(sess[0])
        return render(request, "verify_id.html", st=st, error=None)

    @app.post("/verify-id")
    async def verify_id(request: Request):
        sess = current(request)
        if not sess:
            return go("/login")
        form = await form_checked(request)
        upload = form["_files"].get("card")
        error = None
        if upload is None:
            error = "Choose a photo of your student card."
        else:
            data = await upload.read(settings.id_photo_max_bytes + 1)
            try:
                quad.submit_id_card(sess[0], data)
            except QuadError as exc:
                error = str(exc)
        return render(request, "verify_id.html", 400 if error else 200, st=quad.status(sess[0]), error=error)

    @app.get("/profile", response_class=HTMLResponse)
    def profile_page(request: Request):
        sess = current(request)
        if not sess:
            return go("/login")
        uid = sess[0]
        return render(
            request,
            "profile.html",
            prof=quad.get_profile(uid) or {},
            st=quad.status(uid),
            dating_confirmed=_dating_confirmed(uid),
            error=None,
            genders=rules.GENDERS,
        )

    def _dating_confirmed(uid: int) -> bool:
        with quad.engine.connect() as conn:
            p = quad.person(conn, uid)
            return bool(p and p.dating_confirmed and not p.no_dating)

    @app.post("/profile")
    async def profile_save(request: Request):
        sess = current(request)
        if not sess:
            return go("/login")
        uid = sess[0]
        form = await form_checked(request)
        form["interested_in"] = ",".join(g for g in rules.GENDERS if form.get(f"want_{g}"))
        try:
            quad.save_profile(uid, form)
        except QuadError as exc:
            return render(
                request,
                "profile.html",
                400,
                prof=form,
                st=quad.status(uid),
                dating_confirmed=_dating_confirmed(uid),
                error=str(exc),
                genders=rules.GENDERS,
            )
        return go("/home")

    @app.get("/dating-rules", response_class=HTMLResponse)
    def dating_rules_page(request: Request):
        sess = current(request)
        if not sess:
            return go("/login")
        return render(request, "dating_rules.html", st=quad.status(sess[0]))

    @app.post("/dating-rules")
    async def dating_rules_confirm(request: Request):
        sess = current(request)
        if not sess:
            return go("/login")
        form = await form_checked(request)
        if not (form.get("adult") and form.get("rules")):
            raise QuadError("Tick both boxes to turn on dating.")
        quad.confirm_dating(sess[0])
        return go("/profile")

    # ------------------------------------------------------------------ discover, matches, chat
    @app.get("/discover", response_class=HTMLResponse)
    def discover(request: Request, mode: str = "friends", scope: str = "mine", year: str = "", q: str = ""):
        uid, redirect = gate(request)
        if redirect:
            return redirect
        if mode not in rules.MODES:
            mode = "friends"
        year_n = int(year) if year.isdigit() else None
        prof = quad.get_profile(uid) or {}
        cards = quad.discover(uid, mode, scope=scope, year=year_n, query=q[:60]) if prof.get(f"{mode}_on") else []
        return render(
            request,
            "discover.html",
            mode=mode,
            scope=scope,
            year=year,
            q=q,
            cards=cards,
            mode_on=bool(prof.get(f"{mode}_on")),
            adult=quad.status(uid).adult,
        )

    @app.post("/swipe")
    async def swipe(request: Request):
        uid, redirect = gate(request)
        if redirect:
            return redirect
        form = await form_checked(request)
        mode = str(form.get("mode") or "")
        target = int(str(form.get("target") or "0") or 0)
        match_id = quad.swipe(uid, target, mode, like=form.get("action") == "like")
        if match_id:
            return go(f"/chat/{match_id}?new=1")
        back = f"/discover?mode={mode}"
        for key in ("scope", "year", "q"):
            if form.get(key):
                back += f"&{key}={form[key]}"
        return go(back)

    @app.get("/matches", response_class=HTMLResponse)
    def matches_page(request: Request):
        uid, redirect = gate(request)
        if redirect:
            return redirect
        return render(request, "matches.html", items=quad.my_matches(uid))

    @app.get("/chat/{match_id}", response_class=HTMLResponse)
    def chat_page(request: Request, match_id: int, new: int = 0):
        uid, redirect = gate(request)
        if redirect:
            return redirect
        return render(request, "chat.html", chat=quad.chat(uid, match_id), new=bool(new), reasons=REPORT_REASONS)

    @app.post("/chat/{match_id}")
    async def chat_send(request: Request, match_id: int):
        uid, redirect = gate(request)
        if redirect:
            return redirect
        form = await form_checked(request)
        quad.send_message(uid, match_id, str(form.get("body") or ""))
        return go(f"/chat/{match_id}#end")

    @app.get("/api/chat/{match_id}")
    def chat_poll(request: Request, match_id: int, after: int = 0):
        uid, redirect = gate(request)
        if redirect:
            return JSONResponse({"error": "signed out"}, status_code=401)
        data = quad.chat(uid, match_id, after_id=after)
        return {
            "messages": [
                {"id": m["id"], "mine": m["mine"], "body": m["body"], "at": m["created_at"].strftime("%H:%M")}
                for m in data["messages"]
            ]
        }

    @app.post("/api/chat/{match_id}")
    async def chat_send_api(request: Request, match_id: int):
        uid, redirect = gate(request)
        if redirect:
            return JSONResponse({"error": "signed out"}, status_code=401)
        form = await form_checked(request)
        msg_id = quad.send_message(uid, match_id, str(form.get("body") or ""))
        return {"id": msg_id}

    @app.post("/unmatch/{match_id}")
    async def unmatch(request: Request, match_id: int):
        uid, redirect = gate(request, need_verified=False)
        if redirect:
            return redirect
        await form_checked(request)
        quad.unmatch(uid, match_id)
        return go("/matches")

    @app.post("/block")
    async def block(request: Request):
        uid, redirect = gate(request, need_verified=False, need_profile=False)
        if redirect:
            return redirect
        form = await form_checked(request)
        quad.block(uid, int(str(form.get("target") or "0") or 0))
        return render(
            request,
            "message.html",
            title="Blocked",
            text="You won't see each other again.",
            link=("/matches", "Back to matches"),
        )

    @app.post("/report")
    async def report(request: Request):
        uid, redirect = gate(request, need_verified=False, need_profile=False)
        if redirect:
            return redirect
        form = await form_checked(request)
        target = int(str(form.get("target") or "0") or 0)
        match_id = int(str(form.get("match_id"))) if str(form.get("match_id") or "").isdigit() else None
        quad.report(uid, target, str(form.get("reason") or ""), str(form.get("details") or ""), match_id)
        if form.get("also_block"):
            quad.block(uid, target)
        return render(
            request,
            "message.html",
            title="Thanks for telling us",
            text="Our team will look at it. If you're in danger, call 112 now.",
            link=("/matches", "Back to matches"),
        )

    # ------------------------------------------------------------------ settings
    @app.get("/settings", response_class=HTMLResponse)
    def settings_page(request: Request):
        sess = current(request)
        if not sess:
            return go("/login")
        return render(request, "settings.html", st=quad.status(sess[0]), error=None)

    @app.post("/delete-account")
    async def delete_account(request: Request):
        sess = current(request)
        if not sess:
            return go("/login")
        form = await form_checked(request)
        try:
            quad.delete_account(sess[0], str(form.get("password") or ""))
        except QuadError as exc:
            return render(request, "settings.html", 400, st=quad.status(sess[0]), error=str(exc))
        resp = render(
            request,
            "message.html",
            title="Account deleted",
            text="Your account and everything in it are gone.",
            user_id=None,
            is_admin=False,
        )
        resp.delete_cookie(SESSION_COOKIE)
        return resp

    # ------------------------------------------------------------------ admin
    def admin_gate(request: Request) -> int | None:
        sess = current(request)
        if sess and quad_is_admin(sess[0]):
            return sess[0]
        return None

    @app.get("/admin", response_class=HTMLResponse)
    def admin(request: Request):
        aid = admin_gate(request)
        if aid is None:
            return go("/login")
        return render(
            request,
            "admin.html",
            stats=quad.stats(),
            checks=quad.pending_id_checks(aid),
            reports=quad.open_reports(aid),
            today=clock.now().date(),
        )

    @app.get("/admin/id/{check_id}/photo")
    def admin_photo(request: Request, check_id: int):
        aid = admin_gate(request)
        if aid is None:
            return PlainTextResponse("not found", status_code=404)
        found = quad.id_photo(aid, check_id)
        if found is None:
            return PlainTextResponse("not found", status_code=404)
        data, mime = found
        return Response(data, media_type=mime, headers={"Cache-Control": "no-store"})

    @app.post("/admin/id/{check_id}")
    async def admin_review(request: Request, check_id: int):
        aid = admin_gate(request)
        if aid is None:
            return go("/login")
        form = await form_checked(request)
        until = None
        if form.get("valid_until"):
            try:
                until = date.fromisoformat(str(form["valid_until"]))
            except ValueError as exc:
                raise QuadError("Use a date like 2027-08-31.") from exc
        quad.review_id_card(
            aid,
            check_id,
            approve=form.get("decision") == "approve",
            valid_until=until,
            reason=str(form.get("reason") or ""),
            close_dating=bool(form.get("close_dating")),
        )
        return go("/admin")

    @app.get("/admin/report/{report_id}", response_class=HTMLResponse)
    def admin_report(request: Request, report_id: int):
        aid = admin_gate(request)
        if aid is None:
            return go("/login")
        rep = next((r for r in quad.open_reports(aid) if r["id"] == report_id), None)
        if rep is None:
            return go("/admin")
        return render(request, "admin_report.html", rep=rep, chat=quad.reported_chat(aid, report_id))

    @app.post("/admin/report/{report_id}")
    async def admin_resolve(request: Request, report_id: int):
        aid = admin_gate(request)
        if aid is None:
            return go("/login")
        form = await form_checked(request)
        quad.resolve_report(aid, report_id, str(form.get("action") or ""), str(form.get("note") or ""))
        return go("/admin")

    @app.post("/admin/users")
    async def admin_users(request: Request):
        aid = admin_gate(request)
        if aid is None:
            return go("/login")
        form = await form_checked(request)
        found = quad.find_user(aid, str(form.get("email") or ""))
        if found and form.get("action") == "ban":
            quad.ban(aid, found["id"], str(form.get("note") or "banned by admin"))
            found = quad.find_user(aid, found["email"])
        elif found and form.get("action") == "unban":
            quad.unban(aid, found["id"])
            found = quad.find_user(aid, found["email"])
        return render(request, "admin_user.html", found=found, email=form.get("email"), now=clock.now())

    @app.post("/admin/maintenance")
    async def admin_maintenance(request: Request):
        """For an outside cron on hosts that sleep: Authorization: Bearer <QUAD_SECRET_KEY>."""
        auth = request.headers.get("authorization", "")
        if not hmac.compare_digest(auth, f"Bearer {settings.secret_key}"):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return quad.maintenance()

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics(request: Request):
        auth = request.headers.get("authorization", "")
        if not hmac.compare_digest(auth, f"Bearer {settings.secret_key}"):
            return PlainTextResponse("unauthorized", status_code=401)
        lines = [f"quad_{k} {v}" for k, v in quad.stats().items()]
        return "\n".join(lines) + "\n"

    templates.env.filters["ago"] = _ago
    return app


def _ago(value: datetime | None) -> str:
    if value is None:
        return ""
    delta = clock.now() - value
    if delta.days >= 1:
        return value.strftime("%d %b")
    minutes = int(delta.total_seconds() // 60)
    if minutes < 1:
        return "now"
    if minutes < 60:
        return f"{minutes} min"
    return value.strftime("%H:%M")
