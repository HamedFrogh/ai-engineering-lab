"""Everything the website does, without the web: accounts, verification, profiles, matching, chat, moderation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from sqlalchemy import and_, delete, exists, func, insert, or_, select, update
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import IntegrityError

from . import clock, db, ratelimit, rules
from .config import Settings, University
from .db import (
    admin_actions,
    blocks,
    email_codes,
    id_checks,
    matches,
    messages,
    profiles,
    reports,
    sessions,
    swipes,
    users,
)
from .mailer import Mailer
from .ratelimit import RateLimited
from .security import (
    DUMMY_HASH,
    PhotoBox,
    check_password,
    hash_password,
    keyed_hash,
    new_code,
    new_token,
    sha256,
    sniff_image,
)

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9.\-]{1,190}\.[A-Za-z]{2,24}$")
REPORT_REASONS = ("harassment", "fake", "underage", "spam", "inappropriate", "safety", "other")
SESSION_DAYS = 30
CODE_MINUTES = 30
MESSAGE_MAX = 1000
ENDED_CHAT_KEEP_DAYS = 30


class QuadError(Exception):
    """A problem to show the user, in plain words."""


__all__ = ["Quad", "QuadError", "RateLimited"]


@dataclass
class Status:
    email_verified: bool
    needs_id_card: bool
    id_status: str | None  # pending | approved | rejected | expired | None
    id_reason: str | None
    verified: bool
    verified_until: datetime | None
    has_profile: bool
    adult: bool
    banned: bool


def _tags(raw: str | None, limit: int = 15, length: int = 30) -> str:
    items: list[str] = []
    for part in (raw or "").replace(";", ",").split(","):
        tag = " ".join(part.strip().lower().split())[:length]
        if tag and tag not in items:
            items.append(tag)
    return ",".join(items[:limit])


def _clean(value: str | None, length: int) -> str | None:
    if value is None:
        return None
    value = " ".join(value.replace("\r", "").split(" ")).strip()
    return value[:length] or None


def next_cutoff(uni: University, today: date) -> datetime:
    """The next yearly date a university's verification runs out (e.g. 31 August)."""
    month, day = (int(x) for x in uni.verified_until.split("-"))
    candidate = date(today.year, month, min(day, 28 if month == 2 else day))
    if candidate <= today:
        candidate = date(today.year + 1, candidate.month, candidate.day)
    return datetime(candidate.year, candidate.month, candidate.day, 23, 59, 59)


class Quad:
    def __init__(self, settings: Settings, engine: Engine | None = None, mailer: Mailer | None = None):
        self.settings = settings
        self.engine = engine or db.make_engine(settings.database_url)
        db.init(self.engine)
        self.mailer = mailer or Mailer(settings)
        self.photos = PhotoBox(settings.secret_key)
        self.limits = settings.limits

    # ------------------------------------------------------------------ helpers
    def _user(self, conn: Connection, user_id: int):
        return conn.execute(select(users).where(users.c.id == user_id)).mappings().first()

    def person(self, conn: Connection, user_id: int) -> rules.Person | None:
        row = (
            conn.execute(
                select(users, profiles)
                .outerjoin(profiles, profiles.c.user_id == users.c.id)
                .where(users.c.id == user_id)
            )
            .mappings()
            .first()
        )
        return self._person(row) if row else None

    @staticmethod
    def _person(row) -> rules.Person:
        has_profile = row.get("display_name") is not None
        return rules.Person(
            id=row["id"],
            university_id=row["university_id"],
            birth_date=row["birth_date"],
            status=row["status"],
            hidden=bool(row["hidden"]),
            verified_until=row["verified_until"],
            no_dating=bool(row["no_dating"]),
            dating_confirmed=row["dating_confirmed_at"] is not None,
            friends_on=bool(row.get("friends_on")),
            study_on=bool(row.get("study_on")),
            dating_on=bool(row.get("dating_on")),
            gender=row.get("gender"),
            interested_in=frozenset(t for t in (row.get("interested_in") or "").split(",") if t),
            has_profile=has_profile,
        )

    def is_admin(self, conn: Connection, user_id: int) -> bool:
        row = self._user(conn, user_id)
        return bool(
            row
            and row["status"] == "active"
            and row["email_verified_at"] is not None
            and self.settings.is_admin_email(row["email"])
        )

    def _log_admin(self, conn: Connection, admin_id: int, action: str, target: int | None, note: str = "") -> None:
        conn.execute(
            insert(admin_actions).values(
                admin_id=admin_id, action=action, target_user_id=target, note=note[:300], created_at=clock.now()
            )
        )

    def _require_admin(self, conn: Connection, admin_id: int) -> None:
        if not self.is_admin(conn, admin_id):
            raise QuadError("Admins only.")

    # ------------------------------------------------------------------ accounts
    def signup(self, email: str, password: str, birth_date: date, ip: str = "-") -> None:
        """Create an account and send a code. Answers the same way whether or not the email is taken,
        so nobody can use the form to find out who has an account."""
        email = email.strip().lower()
        if not EMAIL_RE.match(email):
            raise QuadError("That doesn't look like an email address.")
        uni = self.settings.university_for_email(email)
        if uni is None:
            raise QuadError("Use your university email. This university isn't on Quad yet.")
        if len(password) < 10 or len(password) > 200:
            raise QuadError("Use a password of at least 10 characters.")
        today = clock.now().date()
        age = rules.age_on(birth_date, today)
        if age < 15 or age > 100:
            raise QuadError("Check your date of birth.")
        with self.engine.begin() as conn:
            ratelimit.hit(conn, f"signup:{ip}", self.limits.signups_per_hour_per_ip, timedelta(hours=1), "signup")
            existing = conn.execute(select(users.c.id).where(users.c.email == email)).scalar()
            if existing is not None:
                try:
                    ratelimit.hit(conn, f"code:{existing}", self.limits.codes_per_hour, timedelta(hours=1), "code")
                except RateLimited:
                    return
                self.mailer.send(
                    email,
                    f"{self.settings.site_name}: someone tried to sign up with your email",
                    "Someone tried to create an account with this address, which already has one.\n"
                    "If it was you, log in or reset your password. If not, you can ignore this email.",
                )
                return
            user_id = conn.execute(
                insert(users).values(
                    email=email,
                    password_hash=hash_password(password),
                    university_id=uni.id,
                    birth_date=birth_date,
                    created_at=clock.now(),
                    status="active",
                    hidden=False,
                    no_dating=False,
                )
            ).inserted_primary_key[0]
            self._send_code(conn, user_id, email, "verify")

    def _send_code(self, conn: Connection, user_id: int, email: str, purpose: str) -> None:
        ratelimit.hit(conn, f"code:{user_id}", self.limits.codes_per_hour, timedelta(hours=1), "code")
        conn.execute(
            update(email_codes)
            .where(email_codes.c.user_id == user_id, email_codes.c.purpose == purpose, email_codes.c.used_at.is_(None))
            .values(used_at=clock.now())
        )
        code = new_code()
        conn.execute(
            insert(email_codes).values(
                user_id=user_id,
                purpose=purpose,
                code_hash=keyed_hash(self.settings.secret_key, code),
                expires_at=clock.now() + timedelta(minutes=CODE_MINUTES),
                attempts=0,
            )
        )
        if purpose == "verify":
            subject = f"{self.settings.site_name}: your code is {code}"
            body = f"Your {self.settings.site_name} code is {code}\nIt works for {CODE_MINUTES} minutes."
        else:
            subject = f"{self.settings.site_name}: password reset code {code}"
            body = (
                f"Your password reset code is {code}\nIt works for {CODE_MINUTES} minutes.\n"
                "If you didn't ask for this, you can ignore this email."
            )
        self.mailer.send(email, subject, body)

    def _use_code(self, conn: Connection, user_id: int, purpose: str, code: str) -> bool:
        row = (
            conn.execute(
                select(email_codes)
                .where(
                    email_codes.c.user_id == user_id,
                    email_codes.c.purpose == purpose,
                    email_codes.c.used_at.is_(None),
                    email_codes.c.expires_at > clock.now(),
                )
                .order_by(email_codes.c.id.desc())
            )
            .mappings()
            .first()
        )
        if row is None or row["attempts"] >= self.limits.code_attempts:
            return False
        if keyed_hash(self.settings.secret_key, code.strip()) != row["code_hash"]:
            conn.execute(
                update(email_codes).where(email_codes.c.id == row["id"]).values(attempts=email_codes.c.attempts + 1)
            )
            return False
        conn.execute(update(email_codes).where(email_codes.c.id == row["id"]).values(used_at=clock.now()))
        return True

    def resend_code(self, email: str) -> None:
        email = email.strip().lower()
        with self.engine.begin() as conn:
            row = conn.execute(select(users).where(users.c.email == email)).mappings().first()
            if row is None or row["email_verified_at"] is not None:
                return
            try:
                self._send_code(conn, row["id"], email, "verify")
            except RateLimited:
                return

    def verify_email(self, email: str, code: str) -> int:
        email = email.strip().lower()
        bad = QuadError("That code didn't work. Check it, or ask for a new one.")
        with self.engine.begin() as conn:
            row = conn.execute(select(users).where(users.c.email == email)).mappings().first()
            # A wrong guess must be committed (it counts toward the lock), so don't raise inside the transaction.
            ok = row is not None and self._use_code(conn, row["id"], "verify", code)
            if ok:
                self._mark_verified(conn, row)
        if not ok:
            raise bad
        return row["id"]

    def _mark_verified(self, conn: Connection, row) -> None:
        conn.execute(update(users).where(users.c.id == row["id"]).values(email_verified_at=clock.now()))
        uni = self.settings.university(row["university_id"])
        if uni is not None and not uni.require_id_card:
            conn.execute(
                update(users).where(users.c.id == row["id"]).values(verified_until=next_cutoff(uni, clock.now().date()))
            )

    def login(self, email: str, password: str, ip: str = "-") -> tuple[str, int]:
        """Returns (session token, user id). Raises QuadError with one message for every kind of failure."""
        email = email.strip().lower()
        bad = QuadError("Email or password is wrong.")
        with self.engine.begin() as conn:
            ratelimit.hit(conn, f"login-ip:{ip}", self.limits.logins_per_15min_per_ip, timedelta(minutes=15), "login")
            ratelimit.hit(
                conn, f"login:{email}", self.limits.logins_per_15min_per_email, timedelta(minutes=15), "login"
            )
        with self.engine.begin() as conn:
            row = conn.execute(select(users).where(users.c.email == email)).mappings().first()
            if row is None:
                check_password(password, DUMMY_HASH)
                raise bad
            if not check_password(password, row["password_hash"]):
                raise bad
            if row["status"] == "banned":
                raise QuadError("This account was closed for breaking the rules.")
            if row["email_verified_at"] is None:
                try:
                    with conn.begin_nested():
                        self._send_code(conn, row["id"], email, "verify")
                except RateLimited:
                    pass
                unconfirmed = True
            else:
                return self._new_session(conn, row["id"]), row["id"]
        if unconfirmed:
            raise QuadError("Confirm your email first. We sent you a new code.")
        raise bad

    def _new_session(self, conn: Connection, user_id: int) -> str:
        token = new_token()
        conn.execute(
            insert(sessions).values(
                token_hash=sha256(token),
                user_id=user_id,
                csrf=new_token(),
                created_at=clock.now(),
                expires_at=clock.now() + timedelta(days=SESSION_DAYS),
            )
        )
        return token

    def session(self, token: str | None) -> tuple[int, str] | None:
        """(user id, csrf token) for a live session of an active user."""
        if not token:
            return None
        with self.engine.connect() as conn:
            row = conn.execute(
                select(sessions.c.user_id, sessions.c.csrf)
                .join(users, users.c.id == sessions.c.user_id)
                .where(
                    sessions.c.token_hash == sha256(token),
                    sessions.c.expires_at > clock.now(),
                    users.c.status == "active",
                )
            ).first()
            return (row[0], row[1]) if row else None

    def logout(self, token: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(delete(sessions).where(sessions.c.token_hash == sha256(token)))

    def request_reset(self, email: str) -> None:
        email = email.strip().lower()
        with self.engine.begin() as conn:
            row = conn.execute(select(users).where(users.c.email == email)).mappings().first()
            if row is None or row["status"] != "active":
                return
            try:
                self._send_code(conn, row["id"], email, "reset")
            except RateLimited:
                return

    def reset_password(self, email: str, code: str, new_password: str) -> None:
        email = email.strip().lower()
        if len(new_password) < 10 or len(new_password) > 200:
            raise QuadError("Use a password of at least 10 characters.")
        with self.engine.begin() as conn:
            row = conn.execute(select(users).where(users.c.email == email)).mappings().first()
            ok = row is not None and self._use_code(conn, row["id"], "reset", code)
            if ok:
                self._set_password(conn, row, new_password)
        if not ok:
            raise QuadError("That code didn't work. Check it, or ask for a new one.")

    @staticmethod
    def _set_password(conn: Connection, row, new_password: str) -> None:
        values: dict = {"password_hash": hash_password(new_password)}
        if row["email_verified_at"] is None:
            values["email_verified_at"] = clock.now()  # the code proves they read the mailbox
        conn.execute(update(users).where(users.c.id == row["id"]).values(**values))
        conn.execute(delete(sessions).where(sessions.c.user_id == row["id"]))

    def delete_account(self, user_id: int, password: str) -> None:
        with self.engine.begin() as conn:
            row = self._user(conn, user_id)
            if row is None or not check_password(password, row["password_hash"]):
                raise QuadError("That password is wrong.")
            conn.execute(delete(users).where(users.c.id == user_id))

    # ------------------------------------------------------------------ verification
    def status(self, user_id: int) -> Status:
        with self.engine.connect() as conn:
            row = self._user(conn, user_id)
            uni = self.settings.university(row["university_id"])
            check = (
                conn.execute(select(id_checks).where(id_checks.c.user_id == user_id).order_by(id_checks.c.id.desc()))
                .mappings()
                .first()
            )
            has_profile = conn.execute(select(profiles.c.user_id).where(profiles.c.user_id == user_id)).first()
        now = clock.now()
        return Status(
            email_verified=row["email_verified_at"] is not None,
            needs_id_card=bool(uni and uni.require_id_card),
            id_status=check["status"] if check else None,
            id_reason=check["reason"] if check else None,
            verified=row["verified_until"] is not None and row["verified_until"] > now,
            verified_until=row["verified_until"],
            has_profile=has_profile is not None,
            adult=rules.age_on(row["birth_date"], now.date()) >= 18,
            banned=row["status"] == "banned",
        )

    def submit_id_card(self, user_id: int, data: bytes) -> None:
        if len(data) > self.settings.id_photo_max_bytes:
            raise QuadError("That photo is too big. Use one under 5 MB.")
        mime = sniff_image(data)
        if mime is None:
            raise QuadError("Upload a JPEG, PNG or WebP photo of your student card.")
        with self.engine.begin() as conn:
            row = self._user(conn, user_id)
            if row is None or row["email_verified_at"] is None:
                raise QuadError("Confirm your email first.")
            uni = self.settings.university(row["university_id"])
            if uni is None or not uni.require_id_card:
                raise QuadError("Your university doesn't need a card check.")
            ratelimit.hit(conn, f"idcard:{user_id}", self.limits.id_uploads_per_day, timedelta(days=1), "upload")
            if self.settings.demo_mode and uni.demo_only:
                # Public demo: nobody reviews cards, so the photo is never stored and the check passes at once.
                now = clock.now()
                conn.execute(
                    insert(id_checks).values(
                        user_id=user_id, photo=None, mime=None, submitted_at=now, status="approved", reviewed_at=now
                    )
                )
                conn.execute(
                    update(users).where(users.c.id == user_id).values(verified_until=next_cutoff(uni, now.date()))
                )
                return
            # A new upload replaces one still waiting; the old photo is deleted.
            conn.execute(
                update(id_checks)
                .where(id_checks.c.user_id == user_id, id_checks.c.status == "pending")
                .values(status="replaced", photo=None, reviewed_at=clock.now())
            )
            conn.execute(
                insert(id_checks).values(
                    user_id=user_id, photo=self.photos.seal(data), mime=mime, submitted_at=clock.now(), status="pending"
                )
            )

    def pending_id_checks(self, admin_id: int) -> list[dict]:
        with self.engine.connect() as conn:
            self._require_admin(conn, admin_id)
            rows = conn.execute(
                select(
                    id_checks.c.id,
                    id_checks.c.submitted_at,
                    users.c.id.label("user_id"),
                    users.c.email,
                    users.c.university_id,
                    users.c.birth_date,
                    profiles.c.display_name,
                )
                .join(users, users.c.id == id_checks.c.user_id)
                .outerjoin(profiles, profiles.c.user_id == users.c.id)
                .where(id_checks.c.status == "pending")
                .order_by(id_checks.c.submitted_at)
            ).mappings()
            today = clock.now().date()
            return [dict(r) | {"age": rules.age_on(r["birth_date"], today)} for r in rows]

    def id_photo(self, admin_id: int, check_id: int) -> tuple[bytes, str] | None:
        with self.engine.begin() as conn:
            self._require_admin(conn, admin_id)
            row = conn.execute(select(id_checks).where(id_checks.c.id == check_id)).mappings().first()
            if row is None or row["photo"] is None:
                return None
            self._log_admin(conn, admin_id, "view_id_photo", row["user_id"], f"check {check_id}")
            data = self.photos.open(row["photo"])
            return (data, row["mime"]) if data else None

    def review_id_card(
        self,
        admin_id: int,
        check_id: int,
        approve: bool,
        valid_until: date | None = None,
        reason: str = "",
        close_dating: bool = False,
    ) -> None:
        """Approve or reject. Either way the photo is deleted; only the outcome and the expiry date stay."""
        with self.engine.begin() as conn:
            self._require_admin(conn, admin_id)
            row = conn.execute(select(id_checks).where(id_checks.c.id == check_id)).mappings().first()
            if row is None or row["status"] != "pending":
                raise QuadError("That check was already handled.")
            user = self._user(conn, row["user_id"])
            uni = self.settings.university(user["university_id"])
            now = clock.now()
            if approve:
                cutoff = next_cutoff(uni, now.date()) if uni else now + timedelta(days=365)
                until = cutoff
                if valid_until is not None:
                    if valid_until <= now.date():
                        raise QuadError("The card has already run out.")
                    until = min(cutoff, datetime(valid_until.year, valid_until.month, valid_until.day, 23, 59, 59))
                values: dict = {"verified_until": until}
                if close_dating:
                    values["no_dating"] = True
                    values["dating_confirmed_at"] = None
                conn.execute(update(users).where(users.c.id == user["id"]).values(**values))
                if close_dating:
                    conn.execute(update(profiles).where(profiles.c.user_id == user["id"]).values(dating_on=False))
                    self._end_matches(conn, user["id"], mode="dating")
            conn.execute(
                update(id_checks)
                .where(id_checks.c.id == check_id)
                .values(
                    status="approved" if approve else "rejected",
                    photo=None,
                    mime=None,
                    reviewed_at=now,
                    reviewer_id=admin_id,
                    reason=(reason or "")[:200] or None,
                )
            )
            self._log_admin(
                conn,
                admin_id,
                "approve_id" if approve else "reject_id",
                user["id"],
                (reason or "") + (" (dating closed)" if close_dating else ""),
            )

    # ------------------------------------------------------------------ profiles
    def get_profile(self, user_id: int) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(profiles).where(profiles.c.user_id == user_id)).mappings().first()
            return dict(row) if row else None

    def save_profile(self, user_id: int, form: dict) -> None:
        name = _clean(form.get("display_name"), 40)
        if not name:
            raise QuadError("Add the first name people will see.")
        year = form.get("year_of_study")
        try:
            year = int(year) if year not in (None, "") else None
        except (TypeError, ValueError):
            year = None
        if year is not None and not 1 <= year <= 8:
            year = None
        modes = {m: bool(form.get(f"{m}_on")) for m in rules.MODES}
        gender = form.get("gender") or None
        interested = _tags(form.get("interested_in"), limit=3)
        interested = ",".join(g for g in interested.split(",") if g in rules.GENDERS)
        with self.engine.begin() as conn:
            user = self._user(conn, user_id)
            today = clock.now().date()
            if modes["dating"]:
                if rules.age_on(user["birth_date"], today) < 18 or user["no_dating"]:
                    raise QuadError("Dating is only open to students who are 18 or over.")
                if user["dating_confirmed_at"] is None:
                    raise QuadError("Confirm the dating rules first.")
                if gender not in rules.GENDERS or not interested:
                    raise QuadError("For dating, choose your gender and who you'd like to meet.")
            values = {
                "display_name": name,
                "year_of_study": year,
                "program": _clean(form.get("program"), 80),
                "bio": _clean(form.get("bio"), 500),
                "interests": _tags(form.get("interests")),
                "courses": _tags(form.get("courses"), length=20),
                "languages": _tags(form.get("languages"), limit=8, length=20),
                "friends_on": modes["friends"],
                "study_on": modes["study"],
                "dating_on": modes["dating"],
                "gender": gender if gender in rules.GENDERS else None,
                "interested_in": interested or None,
                "dating_bio": _clean(form.get("dating_bio"), 300),
                "updated_at": clock.now(),
            }
            exists_row = conn.execute(select(profiles.c.user_id).where(profiles.c.user_id == user_id)).first()
            if exists_row:
                conn.execute(update(profiles).where(profiles.c.user_id == user_id).values(**values))
            else:
                conn.execute(insert(profiles).values(user_id=user_id, **values))
            for mode, on in modes.items():
                if not on:
                    self._end_matches(conn, user_id, mode=mode)

    def confirm_dating(self, user_id: int) -> None:
        with self.engine.begin() as conn:
            user = self._user(conn, user_id)
            if rules.age_on(user["birth_date"], clock.now().date()) < 18 or user["no_dating"]:
                raise QuadError("Dating is only open to students who are 18 or over.")
            conn.execute(update(users).where(users.c.id == user_id).values(dating_confirmed_at=clock.now()))

    # ------------------------------------------------------------------ discovery and matching
    def discover(
        self,
        user_id: int,
        mode: str,
        scope: str = "mine",
        year: int | None = None,
        query: str = "",
        limit: int = 20,
        count_view: bool = True,
    ) -> list[dict]:
        if mode not in rules.MODES:
            raise QuadError("Pick friends, study or dating.")
        now = clock.now()
        with self.engine.begin() as conn:
            me = self.person(conn, user_id)
            if me is None or not rules.in_good_standing(me, now):
                raise QuadError("Finish verifying your account first.")
            if not rules.mode_on(me, mode):
                return []
            if count_view:
                ratelimit.hit(conn, f"discover:{user_id}", self.limits.discover_per_hour, timedelta(hours=1), "browse")
            my_profile = conn.execute(select(profiles).where(profiles.c.user_id == user_id)).mappings().first()
            mode_col = {"friends": profiles.c.friends_on, "study": profiles.c.study_on, "dating": profiles.c.dating_on}[
                mode
            ]
            cond = [
                users.c.id != user_id,
                users.c.status == "active",
                users.c.hidden.is_(False),
                users.c.verified_until > now,
                mode_col.is_(True),
                ~exists().where(swipes.c.user_id == user_id, swipes.c.target_id == users.c.id, swipes.c.mode == mode),
                ~exists().where(
                    or_(
                        and_(blocks.c.blocker_id == user_id, blocks.c.blocked_id == users.c.id),
                        and_(blocks.c.blocker_id == users.c.id, blocks.c.blocked_id == user_id),
                    )
                ),
                ~exists().where(
                    matches.c.mode == mode,
                    or_(
                        and_(matches.c.user_a == user_id, matches.c.user_b == users.c.id),
                        and_(matches.c.user_b == user_id, matches.c.user_a == users.c.id),
                    ),
                ),
            ]
            if scope != "all" or not rules.is_adult(me, now.date()):
                cond.append(users.c.university_id == me.university_id)
            if year:
                cond.append(profiles.c.year_of_study == year)
            rows = conn.execute(select(users, profiles).join(profiles, profiles.c.user_id == users.c.id).where(*cond))
            q = query.strip().lower()
            out = []
            for row in rows.mappings():
                cand = self._person(row)
                if not rules.can_pair(me, cand, mode, now, self.settings.minors_friends_with_adults):
                    continue
                prof = dict(row)
                if q and q not in " ".join(
                    str(prof.get(k) or "").lower() for k in ("display_name", "program", "interests", "courses", "bio")
                ):
                    continue
                points, reasons = rules.score(dict(my_profile), prof, mode)
                out.append(self._card(prof, mode, points, reasons))
            out.sort(key=lambda c: (-c["score"], c["user_id"]))
            return out[:limit]

    def _card(self, prof: dict, mode: str, points: int = 0, reasons: list[str] | None = None) -> dict:
        uni = self.settings.university(prof["university_id"])
        card = {
            "user_id": prof["user_id"],
            "display_name": prof["display_name"],
            "university": uni.name if uni else prof["university_id"],
            "year_of_study": prof.get("year_of_study"),
            "program": prof.get("program"),
            "bio": prof.get("bio"),
            "interests": [t for t in (prof.get("interests") or "").split(",") if t],
            "courses": [t for t in (prof.get("courses") or "").split(",") if t],
            "languages": [t for t in (prof.get("languages") or "").split(",") if t],
            "score": points,
            "reasons": reasons or [],
        }
        if mode == "dating":  # dating details are only ever shown inside dating mode
            card["gender"] = prof.get("gender")
            card["dating_bio"] = prof.get("dating_bio")
        return card

    def swipe(self, user_id: int, target_id: int, mode: str, like: bool) -> int | None:
        """Like or pass. Returns the new match id when a like completes a mutual like."""
        if mode not in rules.MODES:
            raise QuadError("Pick friends, study or dating.")
        now = clock.now()
        with self.engine.begin() as conn:
            me = self.person(conn, user_id)
            them = self.person(conn, target_id)
            if (
                me is None
                or them is None
                or not rules.can_pair(me, them, mode, now, self.settings.minors_friends_with_adults)
            ):
                raise QuadError("That profile isn't available.")
            if self._blocked_between(conn, user_id, target_id):
                raise QuadError("That profile isn't available.")
            if like:
                ratelimit.hit(conn, f"like:{user_id}", self.limits.likes_per_day, timedelta(days=1), "like")
            else:
                ratelimit.hit(conn, f"pass:{user_id}", self.limits.passes_per_day, timedelta(days=1), "pass")
            try:
                with conn.begin_nested():
                    conn.execute(
                        insert(swipes).values(
                            user_id=user_id,
                            target_id=target_id,
                            mode=mode,
                            action="like" if like else "pass",
                            created_at=now,
                        )
                    )
            except IntegrityError:
                return None
        if not like:
            return None
        # Checked after our like is committed: of two people liking each other at the same moment,
        # whoever commits second is guaranteed to see the other's like, and the unique key keeps it to one match.
        return self._match_if_mutual(user_id, target_id, mode)

    def _match_if_mutual(self, user_id: int, target_id: int, mode: str) -> int | None:
        a, b = sorted((user_id, target_id))
        with self.engine.begin() as conn:
            back = conn.execute(
                select(swipes.c.id).where(
                    swipes.c.user_id == target_id,
                    swipes.c.target_id == user_id,
                    swipes.c.mode == mode,
                    swipes.c.action == "like",
                )
            ).first()
            if back is None or self._blocked_between(conn, user_id, target_id):
                return None
            try:
                with conn.begin_nested():
                    return conn.execute(
                        insert(matches).values(user_a=a, user_b=b, mode=mode, created_at=clock.now())
                    ).inserted_primary_key[0]
            except IntegrityError:
                return None

    @staticmethod
    def _blocked_between(conn: Connection, a: int, b: int) -> bool:
        return (
            conn.execute(
                select(blocks.c.blocker_id).where(
                    or_(
                        and_(blocks.c.blocker_id == a, blocks.c.blocked_id == b),
                        and_(blocks.c.blocker_id == b, blocks.c.blocked_id == a),
                    )
                )
            ).first()
            is not None
        )

    @staticmethod
    def _end_matches(conn: Connection, user_id: int, other_id: int | None = None, mode: str | None = None) -> None:
        cond = [matches.c.ended_at.is_(None), or_(matches.c.user_a == user_id, matches.c.user_b == user_id)]
        if other_id is not None:
            a, b = sorted((user_id, other_id))
            cond = [matches.c.ended_at.is_(None), matches.c.user_a == a, matches.c.user_b == b]
        if mode is not None:
            cond.append(matches.c.mode == mode)
        conn.execute(update(matches).where(*cond).values(ended_at=clock.now()))

    def my_matches(self, user_id: int) -> list[dict]:
        now = clock.now()
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    select(matches)
                    .where(matches.c.ended_at.is_(None), or_(matches.c.user_a == user_id, matches.c.user_b == user_id))
                    .order_by(matches.c.created_at.desc())
                )
                .mappings()
                .all()
            )
            out = []
            for m in rows:
                other = m["user_b"] if m["user_a"] == user_id else m["user_a"]
                person = self.person(conn, other)
                if person is None or person.status != "active" or person.hidden:
                    continue
                prof = (
                    conn.execute(
                        select(users.c.university_id, profiles)
                        .join(profiles, profiles.c.user_id == users.c.id)
                        .where(users.c.id == other)
                    )
                    .mappings()
                    .first()
                )
                last = (
                    conn.execute(
                        select(messages.c.body, messages.c.sender_id, messages.c.created_at)
                        .where(messages.c.match_id == m["id"])
                        .order_by(messages.c.id.desc())
                        .limit(1)
                    )
                    .mappings()
                    .first()
                )
                out.append(
                    {
                        "match_id": m["id"],
                        "mode": m["mode"],
                        "other": self._card(dict(prof), m["mode"]),
                        "other_verified": rules.is_verified(person, now),
                        "last": dict(last) if last else None,
                    }
                )
            return out

    def _match_for(self, conn: Connection, user_id: int, match_id: int):
        m = conn.execute(select(matches).where(matches.c.id == match_id)).mappings().first()
        if m is None or user_id not in (m["user_a"], m["user_b"]) or m["ended_at"] is not None:
            raise QuadError("That chat isn't available.")
        return m

    def unmatch(self, user_id: int, match_id: int) -> None:
        with self.engine.begin() as conn:
            m = self._match_for(conn, user_id, match_id)
            conn.execute(update(matches).where(matches.c.id == m["id"]).values(ended_at=clock.now()))

    def block(self, user_id: int, other_id: int) -> None:
        if user_id == other_id:
            return
        with self.engine.begin() as conn:
            if self._user(conn, other_id) is None:
                return
            try:
                with conn.begin_nested():
                    conn.execute(insert(blocks).values(blocker_id=user_id, blocked_id=other_id, created_at=clock.now()))
            except IntegrityError:
                pass
            self._end_matches(conn, user_id, other_id)

    # ------------------------------------------------------------------ chat
    def send_message(self, user_id: int, match_id: int, body: str) -> int:
        body = (body or "").replace("\r", "").strip()
        if not body:
            raise QuadError("Write something first.")
        if len(body) > MESSAGE_MAX:
            raise QuadError(f"Keep messages under {MESSAGE_MAX} characters.")
        now = clock.now()
        with self.engine.begin() as conn:
            m = self._match_for(conn, user_id, match_id)
            other = m["user_b"] if m["user_a"] == user_id else m["user_a"]
            me, them = self.person(conn, user_id), self.person(conn, other)
            if not (me and them and rules.in_good_standing(me, now) and rules.in_good_standing(them, now)):
                raise QuadError("Messages are paused until both of you are verified.")
            if self._blocked_between(conn, user_id, other):
                raise QuadError("That chat isn't available.")
            ratelimit.hit(conn, f"msg-min:{user_id}", self.limits.messages_per_minute, timedelta(minutes=1), "message")
            ratelimit.hit(conn, f"msg-day:{user_id}", self.limits.messages_per_day, timedelta(days=1), "message")
            return conn.execute(
                insert(messages).values(match_id=match_id, sender_id=user_id, body=body, created_at=now)
            ).inserted_primary_key[0]

    def chat(self, user_id: int, match_id: int, after_id: int = 0, limit: int = 200) -> dict:
        with self.engine.connect() as conn:
            m = self._match_for(conn, user_id, match_id)
            other = m["user_b"] if m["user_a"] == user_id else m["user_a"]
            prof = (
                conn.execute(
                    select(users.c.university_id, profiles)
                    .join(profiles, profiles.c.user_id == users.c.id)
                    .where(users.c.id == other)
                )
                .mappings()
                .first()
            )
            rows = conn.execute(
                select(messages.c.id, messages.c.sender_id, messages.c.body, messages.c.created_at)
                .where(messages.c.match_id == match_id, messages.c.id > after_id)
                .order_by(messages.c.id.desc())
                .limit(limit)
            ).mappings()
            msgs = [dict(r) | {"mine": r["sender_id"] == user_id} for r in rows][::-1]
            return {
                "match_id": match_id,
                "mode": m["mode"],
                "other": self._card(dict(prof), m["mode"]),
                "messages": msgs,
            }

    # ------------------------------------------------------------------ reports and moderation
    def report(self, user_id: int, target_id: int, reason: str, details: str = "", match_id: int | None = None) -> None:
        if reason not in REPORT_REASONS:
            raise QuadError("Pick a reason.")
        if user_id == target_id:
            raise QuadError("You can't report yourself.")
        with self.engine.begin() as conn:
            if self._user(conn, target_id) is None:
                raise QuadError("That profile isn't available.")
            if match_id is not None:
                m = conn.execute(select(matches).where(matches.c.id == match_id)).mappings().first()
                if m is None or {m["user_a"], m["user_b"]} != {user_id, target_id}:
                    match_id = None
            ratelimit.hit(conn, f"report:{user_id}", self.limits.reports_per_day, timedelta(days=1), "report")
            conn.execute(
                insert(reports).values(
                    reporter_id=user_id,
                    target_id=target_id,
                    match_id=match_id,
                    reason=reason,
                    details=(details or "")[:1000] or None,
                    created_at=clock.now(),
                    status="open",
                )
            )
            reporters = conn.execute(
                select(func.count(func.distinct(reports.c.reporter_id))).where(
                    reports.c.target_id == target_id, reports.c.status == "open"
                )
            ).scalar_one()
            if reporters >= self.limits.reports_to_hide or reason == "underage":
                conn.execute(update(users).where(users.c.id == target_id).values(hidden=True))
                if reason == "underage":
                    # Until an admin looks, take them out of dating entirely.
                    conn.execute(update(profiles).where(profiles.c.user_id == target_id).values(dating_on=False))
                    self._end_matches(conn, target_id, mode="dating")

    def open_reports(self, admin_id: int) -> list[dict]:
        with self.engine.connect() as conn:
            self._require_admin(conn, admin_id)
            rows = conn.execute(
                select(
                    reports,
                    users.c.email.label("target_email"),
                    users.c.status.label("target_status"),
                    profiles.c.display_name.label("target_name"),
                )
                .join(users, users.c.id == reports.c.target_id)
                .outerjoin(profiles, profiles.c.user_id == reports.c.target_id)
                .where(reports.c.status == "open")
                .order_by(reports.c.created_at)
            ).mappings()
            return [dict(r) for r in rows]

    def reported_chat(self, admin_id: int, report_id: int) -> list[dict]:
        """The messages in the chat the reporter reported from, which the reporter shares by reporting.
        Admins can't read any other chat."""
        with self.engine.begin() as conn:
            self._require_admin(conn, admin_id)
            rep = conn.execute(select(reports).where(reports.c.id == report_id)).mappings().first()
            if rep is None or rep["match_id"] is None:
                return []
            self._log_admin(conn, admin_id, "read_reported_chat", rep["target_id"], f"report {report_id}")
            rows = conn.execute(
                select(messages.c.sender_id, messages.c.body, messages.c.created_at)
                .where(messages.c.match_id == rep["match_id"])
                .order_by(messages.c.id.desc())
                .limit(50)
            ).mappings()
            return [dict(r) for r in rows][::-1]

    def resolve_report(self, admin_id: int, report_id: int, action: str, note: str = "") -> None:
        """action: dismiss | ban | close_dating"""
        with self.engine.begin() as conn:
            self._require_admin(conn, admin_id)
            rep = conn.execute(select(reports).where(reports.c.id == report_id)).mappings().first()
            if rep is None or rep["status"] != "open":
                raise QuadError("That report was already handled.")
            target = rep["target_id"]
            if action == "ban":
                self._ban(conn, admin_id, target, note or rep["reason"])
                conn.execute(
                    update(reports)
                    .where(reports.c.target_id == target, reports.c.status == "open")
                    .values(status="actioned", resolved_by=admin_id, resolved_at=clock.now())
                )
                return
            if action == "close_dating":
                conn.execute(update(users).where(users.c.id == target).values(no_dating=True, dating_confirmed_at=None))
                conn.execute(update(profiles).where(profiles.c.user_id == target).values(dating_on=False))
                self._end_matches(conn, target, mode="dating")
                status = "actioned"
            elif action == "dismiss":
                status = "dismissed"
            else:
                raise QuadError("Unknown action.")
            conn.execute(
                update(reports)
                .where(reports.c.id == report_id)
                .values(status=status, resolved_by=admin_id, resolved_at=clock.now())
            )
            still_open = conn.execute(
                select(func.count(func.distinct(reports.c.reporter_id))).where(
                    reports.c.target_id == target, reports.c.status == "open"
                )
            ).scalar_one()
            underage_open = conn.execute(
                select(reports.c.id).where(
                    reports.c.target_id == target, reports.c.status == "open", reports.c.reason == "underage"
                )
            ).first()
            if still_open < self.limits.reports_to_hide and underage_open is None:
                conn.execute(update(users).where(users.c.id == target).values(hidden=False))
            self._log_admin(conn, admin_id, f"report_{action}", target, note)

    def _ban(self, conn: Connection, admin_id: int, target: int, reason: str) -> None:
        conn.execute(update(users).where(users.c.id == target).values(status="banned", ban_reason=reason[:200]))
        conn.execute(delete(sessions).where(sessions.c.user_id == target))
        self._end_matches(conn, target)
        self._log_admin(conn, admin_id, "ban", target, reason)

    def ban(self, admin_id: int, target: int, reason: str) -> None:
        with self.engine.begin() as conn:
            self._require_admin(conn, admin_id)
            if target == admin_id:
                raise QuadError("You can't ban yourself.")
            self._ban(conn, admin_id, target, reason)

    def unban(self, admin_id: int, target: int) -> None:
        with self.engine.begin() as conn:
            self._require_admin(conn, admin_id)
            conn.execute(update(users).where(users.c.id == target).values(status="active", ban_reason=None))
            self._log_admin(conn, admin_id, "unban", target)

    def find_user(self, admin_id: int, email: str) -> dict | None:
        with self.engine.connect() as conn:
            self._require_admin(conn, admin_id)
            row = (
                conn.execute(
                    select(
                        users.c.id,
                        users.c.email,
                        users.c.university_id,
                        users.c.status,
                        users.c.hidden,
                        users.c.verified_until,
                        users.c.ban_reason,
                        users.c.no_dating,
                    ).where(users.c.email == email.strip().lower())
                )
                .mappings()
                .first()
            )
            return dict(row) if row else None

    def stats(self) -> dict:
        now = clock.now()
        with self.engine.connect() as conn:

            def n(q):
                return conn.execute(q).scalar_one()

            return {
                "users": n(select(func.count()).select_from(users)),
                "verified": n(select(func.count()).select_from(users).where(users.c.verified_until > now)),
                "pending_id_checks": n(
                    select(func.count()).select_from(id_checks).where(id_checks.c.status == "pending")
                ),
                "stored_id_photos": n(
                    select(func.count()).select_from(id_checks).where(id_checks.c.photo.is_not(None))
                ),
                "open_reports": n(select(func.count()).select_from(reports).where(reports.c.status == "open")),
                "matches": n(select(func.count()).select_from(matches).where(matches.c.ended_at.is_(None))),
                "messages": n(select(func.count()).select_from(messages)),
            }

    # ------------------------------------------------------------------ housekeeping
    def maintenance(self) -> dict:
        """Delete what we promised not to keep. Safe to run as often as you like."""
        now = clock.now()
        with self.engine.begin() as conn:
            stale = conn.execute(
                update(id_checks)
                .where(
                    id_checks.c.status == "pending",
                    id_checks.c.submitted_at < now - timedelta(days=self.settings.unreviewed_photo_days),
                )
                .values(status="expired", photo=None, mime=None, reason="not reviewed in time, please upload again")
            ).rowcount
            ended = select(matches.c.id).where(
                matches.c.ended_at.is_not(None), matches.c.ended_at < now - timedelta(days=ENDED_CHAT_KEEP_DAYS)
            )
            old_msgs = conn.execute(delete(messages).where(messages.c.match_id.in_(ended))).rowcount
            old_sessions = conn.execute(delete(sessions).where(sessions.c.expires_at < now)).rowcount
            old_codes = conn.execute(
                delete(email_codes).where(
                    or_(email_codes.c.expires_at < now - timedelta(days=1), email_codes.c.used_at.is_not(None))
                )
            ).rowcount
            old_rates = ratelimit.purge(conn)
            # Accounts that never confirmed their email within a week are removed.
            unconfirmed = conn.execute(
                delete(users).where(users.c.email_verified_at.is_(None), users.c.created_at < now - timedelta(days=7))
            ).rowcount
        return {
            "expired_id_photos": stale,
            "deleted_messages": old_msgs,
            "deleted_sessions": old_sessions,
            "deleted_codes": old_codes,
            "deleted_rate_events": old_rates,
            "deleted_unconfirmed_accounts": unconfirmed,
        }
