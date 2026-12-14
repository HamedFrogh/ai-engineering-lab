"""Settings from environment variables, and the list of universities."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path


@dataclass(frozen=True)
class University:
    id: str
    name: str
    city: str
    email_domains: tuple[str, ...]
    require_id_card: bool = True
    verified_until: str = "08-31"  # month-day the verification runs out each year
    demo_only: bool = False


@dataclass(frozen=True)
class Limits:
    likes_per_day: int = 60
    passes_per_day: int = 400
    discover_per_hour: int = 120
    messages_per_minute: int = 10
    messages_per_day: int = 300
    reports_per_day: int = 20
    signups_per_hour_per_ip: int = 5
    logins_per_15min_per_email: int = 10
    logins_per_15min_per_ip: int = 30
    codes_per_hour: int = 3
    code_attempts: int = 5
    id_uploads_per_day: int = 3
    reports_to_hide: int = 3  # distinct reporters before a profile is hidden pending review


@dataclass(frozen=True)
class Settings:
    database_url: str = "sqlite:///quad.db"
    secret_key: str = "dev-secret-change-me"
    admin_emails: frozenset[str] = frozenset()
    dev_mode: bool = True
    demo_mode: bool = False  # public demo: only demo universities, codes shown on screen, card photos not kept
    secure_cookies: bool = False
    mail_backend: str = "console"  # console | smtp | memory
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    mail_from: str = "Quad <no-reply@example.com>"
    contact_email: str = "privacy@your-domain.example"
    site_name: str = "Quad"
    minors_friends_with_adults: bool = False
    id_photo_max_bytes: int = 5 * 1024 * 1024
    unreviewed_photo_days: int = 14
    universities: tuple[University, ...] = ()
    limits: Limits = field(default_factory=Limits)

    def university(self, uni_id: str | None) -> University | None:
        return next((u for u in self.universities if u.id == uni_id), None)

    def university_for_email(self, email: str) -> University | None:
        domain = email.rsplit("@", 1)[-1].lower()
        for uni in self.universities:
            if self.demo_mode and not uni.demo_only:
                continue
            if uni.demo_only and not (self.dev_mode or self.demo_mode):
                continue
            if domain in uni.email_domains:
                return uni
        return None

    def is_admin_email(self, email: str) -> bool:
        return email.lower() in self.admin_emails


def load_universities(path: str | None = None) -> tuple[University, ...]:
    if path:
        raw = Path(path).read_text(encoding="utf-8")
    else:
        raw = resources.files("quad").joinpath("universities.json").read_text(encoding="utf-8")
    data = json.loads(raw)
    unis = []
    seen_domains: set[str] = set()
    for item in data["universities"]:
        domains = tuple(d.lower().strip() for d in item["email_domains"])
        for d in domains:
            if d in seen_domains:
                raise ValueError(f"email domain {d} is listed twice")
            seen_domains.add(d)
        month, day = (int(x) for x in item.get("verified_until", "08-31").split("-"))
        if not (1 <= month <= 12 and 1 <= day <= 31):
            raise ValueError(f"bad verified_until for {item['id']}")
        unis.append(
            University(
                id=item["id"],
                name=item["name"],
                city=item.get("city", ""),
                email_domains=domains,
                require_id_card=bool(item.get("require_id_card", True)),
                verified_until=item.get("verified_until", "08-31"),
                demo_only=bool(item.get("demo_only", False)),
            )
        )
    return tuple(unis)


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def from_env() -> Settings:
    dev = _flag("QUAD_DEV", False)
    demo = _flag("QUAD_DEMO", False)
    secret = os.environ.get("QUAD_SECRET_KEY", "")
    if not secret:
        if not dev:
            raise RuntimeError("QUAD_SECRET_KEY must be set (or QUAD_DEV=1 for local testing)")
        secret = "dev-secret-change-me"
    url = os.environ.get("DATABASE_URL", "sqlite:///quad.db")
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://") :]
    backend = os.environ.get("QUAD_MAIL", "console" if dev or demo else "smtp")
    if backend == "console" and not (dev or demo):
        raise RuntimeError("QUAD_MAIL=console only works with QUAD_DEV=1 or QUAD_DEMO=1; set up SMTP for real users")
    admins = frozenset(e.strip().lower() for e in os.environ.get("QUAD_ADMIN_EMAILS", "").split(",") if e.strip())
    return Settings(
        database_url=url,
        secret_key=secret,
        admin_emails=admins,
        dev_mode=dev,
        demo_mode=demo,
        secure_cookies=_flag("QUAD_SECURE_COOKIES", not dev),
        mail_backend=backend,
        smtp_host=os.environ.get("SMTP_HOST", ""),
        smtp_port=int(os.environ.get("SMTP_PORT", "587")),
        smtp_user=os.environ.get("SMTP_USER", ""),
        smtp_password=os.environ.get("SMTP_PASSWORD", ""),
        mail_from=os.environ.get("QUAD_MAIL_FROM", "Quad <no-reply@example.com>"),
        contact_email=os.environ.get("QUAD_CONTACT_EMAIL", "privacy@your-domain.example"),
        site_name=os.environ.get("QUAD_SITE_NAME", "Quad"),
        minors_friends_with_adults=_flag("QUAD_MINORS_FRIENDS_WITH_ADULTS", False),
        universities=load_universities(os.environ.get("QUAD_UNIVERSITIES")),
    )


def for_tests(**overrides) -> Settings:
    base = {
        "database_url": "sqlite://",
        "secret_key": "test-secret",
        "dev_mode": True,
        "mail_backend": "memory",
        "admin_emails": frozenset({"admin@demo.edu"}),
        "universities": load_universities(),
    }
    base.update(overrides)
    return Settings(**base)
