"""Settings from environment variables. Every price, limit and payment detail can be changed without code."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def _list(name: str, default: str = "") -> list[str]:
    return [p.strip() for p in os.environ.get(name, default).split(",") if p.strip()]


@dataclass
class Pack:
    """Minutes of source video a person can buy. Minutes are counted on the video uploaded, like OpusClip's credits."""

    key: str
    name: str
    minutes: int
    price_kzt: int
    price_usd: int
    blurb: str


DEFAULT_PACKS = [
    Pack("starter", "Starter", 120, 4900, 9, "About 4 podcast episodes or 8 webinars"),
    Pack("pro", "Pro", 600, 14900, 29, "For weekly shows and coaches posting every day"),
    Pack("agency", "Agency", 2000, 39900, 79, "For editors and agencies working for several clients"),
]


@dataclass
class Settings:
    database_url: str = "sqlite:///reelsmith.db"
    secret_key: str = ""
    dev: bool = False
    demo: bool = False  # the public demo: short uploads, small fast renders, sample video
    site_name: str = "Reelsmith"
    base_url: str = ""
    admin_emails: list[str] = field(default_factory=list)
    open_signup: bool = True
    secure_cookies: bool = True
    data_dir: Path = Path("data")

    # speech: "whisper" (local, free), "demo" (offline, for tests), "auto" (whisper if installed, else demo in dev)
    transcriber: str = "auto"
    whisper_model: str = "base"
    whisper_compute: str = "int8"
    # optional AI re-ranking and titles (Gemini free tier); without a key everything still works
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_base: str = "https://generativelanguage.googleapis.com"
    gemini_per_minute: int = 8
    gemini_per_day: int = 400

    # money
    free_minutes: int = 15  # given at sign-up; clips made with free minutes carry a small watermark
    packs: list[Pack] = field(default_factory=lambda: list(DEFAULT_PACKS))
    pay_kaspi: str = ""  # e.g. "Kaspi transfer to +7 7xx xxx xx xx (Hamed F.)"
    pay_international: str = ""  # e.g. "Wise, Payoneer or USDT (TRC20): write to hello@... for details"
    contact: str = ""  # shown on pricing and order pages

    # limits that protect a small server
    max_upload_mb: int = 1024
    max_video_minutes: int = 120
    max_pending_orders: int = 3
    renders_per_project: int = 40
    queued_renders_per_user: int = 6
    render_width: int = 1080
    render_height: int = 1920
    render_preset: str = "veryfast"
    render_crf: int = 21
    workers: int = 1
    job_attempts: int = 3
    lease_seconds: int = 1800
    keep_days: int = 14  # uploaded videos and renders are deleted after this many days
    signups_per_ip_hour: int = 10
    logins_per_ip_15min: int = 40
    sample_dir: Path | None = None  # folder with sample.mp4 and sample.words.json

    @classmethod
    def from_env(cls) -> Settings:
        dev = os.environ.get("REELSMITH_DEV", "") == "1"
        secret = os.environ.get("REELSMITH_SECRET_KEY", "")
        if not secret:
            if not dev:
                raise RuntimeError("Set REELSMITH_SECRET_KEY (a long random string), or REELSMITH_DEV=1 for testing.")
            secret = "dev-secret"
        url = os.environ.get("DATABASE_URL", "sqlite:///reelsmith.db")
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):
                url = "postgresql+psycopg://" + url[len(prefix) :]
        demo = os.environ.get("REELSMITH_DEMO", "") == "1"
        s = cls(
            database_url=url,
            secret_key=secret,
            dev=dev,
            demo=demo,
            site_name=os.environ.get("REELSMITH_SITE_NAME", cls.site_name),
            base_url=os.environ.get("REELSMITH_BASE_URL", ""),
            admin_emails=[e.lower() for e in _list("REELSMITH_ADMIN_EMAILS")],
            open_signup=os.environ.get("REELSMITH_SIGNUP", "open") != "closed",
            secure_cookies=not dev and os.environ.get("REELSMITH_SECURE_COOKIES", "1") == "1",
            data_dir=Path(os.environ.get("REELSMITH_DATA_DIR", "data")),
            transcriber=os.environ.get("REELSMITH_TRANSCRIBER", "auto"),
            whisper_model=os.environ.get("WHISPER_MODEL", cls.whisper_model),
            whisper_compute=os.environ.get("WHISPER_COMPUTE", cls.whisper_compute),
            gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
            gemini_model=os.environ.get("GEMINI_MODEL", cls.gemini_model),
            gemini_per_minute=_int("GEMINI_RPM_CAP", cls.gemini_per_minute),
            gemini_per_day=_int("GEMINI_DAILY_CAP", cls.gemini_per_day),
            free_minutes=_int("REELSMITH_FREE_MINUTES", cls.free_minutes),
            pay_kaspi=os.environ.get("REELSMITH_PAY_KASPI", ""),
            pay_international=os.environ.get("REELSMITH_PAY_INTERNATIONAL", ""),
            contact=os.environ.get("REELSMITH_CONTACT", ""),
            max_upload_mb=_int("REELSMITH_MAX_UPLOAD_MB", 60 if demo else cls.max_upload_mb),
            max_video_minutes=_int("REELSMITH_MAX_VIDEO_MINUTES", 6 if demo else cls.max_video_minutes),
            render_width=_int("REELSMITH_RENDER_WIDTH", 540 if demo else cls.render_width),
            render_height=_int("REELSMITH_RENDER_HEIGHT", 960 if demo else cls.render_height),
            render_preset=os.environ.get("REELSMITH_RENDER_PRESET", "ultrafast" if demo else cls.render_preset),
            render_crf=_int("REELSMITH_RENDER_CRF", 26 if demo else cls.render_crf),
            workers=_int("REELSMITH_WORKERS", cls.workers),
            keep_days=_int("REELSMITH_KEEP_DAYS", 2 if demo else cls.keep_days),
        )
        sample = os.environ.get("REELSMITH_SAMPLE_DIR", "")
        if sample:
            s.sample_dir = Path(sample)
        packs = os.environ.get("REELSMITH_PACKS", "").strip()
        if packs:  # key:name:minutes:kzt:usd;...
            s.packs = []
            for part in packs.split(";"):
                key, name, minutes, kzt, usd = (p.strip() for p in part.split(":"))
                s.packs.append(Pack(key, name, int(minutes), int(kzt), int(usd), ""))
        return s

    @classmethod
    def for_tests(cls, data_dir: Path, **overrides) -> Settings:
        s = cls(
            database_url="sqlite://",
            secret_key="test-secret",
            dev=True,
            secure_cookies=False,
            data_dir=data_dir,
            transcriber="demo",
            admin_emails=["admin@example.com"],
            render_width=270,
            render_height=480,
            render_preset="ultrafast",
            render_crf=30,
            pay_kaspi="Kaspi transfer to +7 700 000 00 00 (Test)",
            pay_international="Wise or USDT: write to test@example.com",
        )
        for k, v in overrides.items():
            setattr(s, k, v)
        return s

    def pack(self, key: str) -> Pack | None:
        return next((p for p in self.packs if p.key == key), None)
