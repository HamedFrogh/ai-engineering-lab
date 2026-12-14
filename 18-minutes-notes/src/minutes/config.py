"""Settings from environment variables."""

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
class UserLimits:
    """What one person may use. Transcription is slow on a free server, so these keep it fair."""

    notes_per_day: int = 20
    audio_minutes_per_day: int = 240
    max_minutes_per_note: int = 180
    max_upload_mb: int = 200


@dataclass
class ProviderCap:
    """Requests the whole site may send to one provider, kept below its free limits."""

    per_minute: int
    per_day: int


@dataclass
class Settings:
    database_url: str = "sqlite:///minutes.db"
    secret_key: str = ""
    dev: bool = False
    site_name: str = "Minutes"
    admin_emails: list[str] = field(default_factory=list)
    invite_code: str = ""
    open_signup: bool = True
    secure_cookies: bool = True
    data_dir: Path = Path("data")
    keep_audio: bool = False  # default: audio is deleted once the transcript is done

    # transcription: "whisper" (local, free), "gemini" (free tier), "demo" (offline, for trying the site),
    # or "auto" (whisper if installed, else gemini if a key is set, else demo in dev mode)
    transcriber: str = "auto"
    whisper_model: str = "base"
    whisper_compute: str = "int8"
    # summary: "gemini" (free tier, falls back to local) or "local" (no AI, runs anywhere)
    summarizer: str = "auto"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_base: str = "https://generativelanguage.googleapis.com"
    caps: dict[str, ProviderCap] = field(default_factory=lambda: {"gemini": ProviderCap(per_minute=8, per_day=400)})
    piece_minutes: int = 10  # long audio is cut into pieces this long before transcription
    workers: int = 1
    job_attempts: int = 3
    lease_seconds: int = 900  # a job not finished in this time is retried (the worker may have died)
    stale_recording_minutes: int = 20  # a recording with no new audio for this long is finished automatically
    limits: UserLimits = field(default_factory=UserLimits)
    signups_per_ip_hour: int = 10
    logins_per_ip_15min: int = 40

    @classmethod
    def from_env(cls) -> Settings:
        dev = os.environ.get("MINUTES_DEV", "") == "1"
        secret = os.environ.get("MINUTES_SECRET_KEY", "")
        if not secret:
            if not dev:
                raise RuntimeError("Set MINUTES_SECRET_KEY (a long random string), or MINUTES_DEV=1 for local testing.")
            secret = "dev-secret"
        url = os.environ.get("DATABASE_URL", "sqlite:///minutes.db")
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):
                url = "postgresql+psycopg://" + url[len(prefix) :]
        s = cls(
            database_url=url,
            secret_key=secret,
            dev=dev,
            site_name=os.environ.get("MINUTES_SITE_NAME", cls.site_name),
            admin_emails=[e.lower() for e in _list("MINUTES_ADMIN_EMAILS")],
            invite_code=os.environ.get("MINUTES_INVITE_CODE", ""),
            open_signup=os.environ.get("MINUTES_SIGNUP", "open") != "closed",
            secure_cookies=not dev and os.environ.get("MINUTES_SECURE_COOKIES", "1") == "1",
            data_dir=Path(os.environ.get("MINUTES_DATA_DIR", "data")),
            keep_audio=os.environ.get("MINUTES_KEEP_AUDIO", "") == "1",
            transcriber=os.environ.get("MINUTES_TRANSCRIBER", "auto"),
            whisper_model=os.environ.get("WHISPER_MODEL", cls.whisper_model),
            whisper_compute=os.environ.get("WHISPER_COMPUTE", cls.whisper_compute),
            summarizer=os.environ.get("MINUTES_SUMMARIZER", "auto"),
            gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
            gemini_model=os.environ.get("GEMINI_MODEL", cls.gemini_model),
            piece_minutes=_int("MINUTES_PIECE_MINUTES", cls.piece_minutes),
            workers=_int("MINUTES_WORKERS", cls.workers),
        )
        s.caps["gemini"] = ProviderCap(_int("GEMINI_RPM_CAP", 8), _int("GEMINI_DAILY_CAP", 400))
        s.limits.notes_per_day = _int("MINUTES_NOTES_PER_DAY", s.limits.notes_per_day)
        s.limits.audio_minutes_per_day = _int("MINUTES_AUDIO_MINUTES_PER_DAY", s.limits.audio_minutes_per_day)
        s.limits.max_minutes_per_note = _int("MINUTES_MAX_MINUTES_PER_NOTE", s.limits.max_minutes_per_note)
        s.limits.max_upload_mb = _int("MINUTES_MAX_UPLOAD_MB", s.limits.max_upload_mb)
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
            summarizer="local",
            admin_emails=["admin@example.com"],
        )
        for k, v in overrides.items():
            setattr(s, k, v)
        return s
