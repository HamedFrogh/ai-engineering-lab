"""Settings from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def _list(name: str, default: str = "") -> list[str]:
    return [p.strip() for p in os.environ.get(name, default).split(",") if p.strip()]


@dataclass
class UserLimits:
    """What one person may use. Free model quotas are shared by everyone on the site, so these stop one
    account from using them all up."""

    messages_per_minute: int = 6
    messages_per_day: int = 150
    tokens_per_day: int = 200_000  # estimated input + output tokens
    uploads_per_day: int = 30
    max_reply_tokens: int = 2048


@dataclass
class ProviderCap:
    """Requests the whole site may send to one provider, kept below the provider's free limits."""

    per_minute: int
    per_day: int


@dataclass
class Settings:
    database_url: str = "sqlite:///agora.db"
    secret_key: str = ""
    dev: bool = False
    site_name: str = "Agora"
    admin_emails: list[str] = field(default_factory=list)
    invite_code: str = ""  # if set, sign-up needs it, so strangers can't drain the free quotas
    open_signup: bool = True
    secure_cookies: bool = True

    gemini_api_key: str = ""
    gemini_models: list[str] = field(default_factory=lambda: ["gemini-3.8-flash"])
    gemini_base: str = "https://generativelanguage.googleapis.com"
    openrouter_api_key: str = ""
    openrouter_models: list[str] = field(default_factory=list)  # empty: use the live list of :free models
    openrouter_base: str = "https://openrouter.ai/api/v1"
    ollama_url: str = ""
    ollama_models: list[str] = field(default_factory=list)  # empty: ask Ollama which models it has
    demo_model: bool = False  # an offline model that echoes, for trying the site with no keys

    caps: dict[str, ProviderCap] = field(
        default_factory=lambda: {
            "gemini": ProviderCap(per_minute=10, per_day=500),
            "openrouter": ProviderCap(per_minute=15, per_day=45),
            "ollama": ProviderCap(per_minute=60, per_day=100_000),
            "demo": ProviderCap(per_minute=100_000, per_day=10_000_000),
        }
    )
    limits: UserLimits = field(default_factory=UserLimits)
    system_prompt: str = (
        "You are a helpful assistant. Answer clearly and use Markdown for structure and code. "
        "If you are not sure, say so."
    )
    first_token_timeout: float = 25.0
    idle_timeout: float = 30.0
    signups_per_ip_hour: int = 10
    logins_per_ip_15min: int = 40
    max_upload_mb: int = 8
    max_file_chars: int = 60_000

    @classmethod
    def from_env(cls) -> Settings:
        dev = os.environ.get("AGORA_DEV", "") == "1"
        secret = os.environ.get("AGORA_SECRET_KEY", "")
        if not secret:
            if not dev:
                raise RuntimeError("Set AGORA_SECRET_KEY (a long random string), or AGORA_DEV=1 for local testing.")
            secret = "dev-secret-not-for-production"
        url = os.environ.get("DATABASE_URL", "sqlite:///agora.db")
        if url.startswith("postgres://"):
            url = "postgresql+psycopg://" + url[len("postgres://") :]
        elif url.startswith("postgresql://"):
            url = "postgresql+psycopg://" + url[len("postgresql://") :]
        s = cls(
            database_url=url,
            secret_key=secret,
            dev=dev,
            site_name=os.environ.get("AGORA_SITE_NAME", "Agora"),
            admin_emails=[e.lower() for e in _list("AGORA_ADMIN_EMAILS")],
            invite_code=os.environ.get("AGORA_INVITE_CODE", ""),
            open_signup=os.environ.get("AGORA_SIGNUP", "open") != "closed",
            secure_cookies=os.environ.get("AGORA_SECURE_COOKIES", "0" if dev else "1") == "1",
            gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
            gemini_models=_list("GEMINI_MODELS", "gemini-3.8-flash"),
            openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", ""),
            openrouter_models=_list("OPENROUTER_MODELS"),
            ollama_url=os.environ.get("OLLAMA_URL", "").rstrip("/"),
            ollama_models=_list("OLLAMA_MODELS"),
            demo_model=os.environ.get("AGORA_DEMO_MODEL", "1" if dev else "0") == "1",
            system_prompt=os.environ.get("AGORA_SYSTEM_PROMPT", cls.system_prompt),
        )
        for name in ("gemini", "openrouter", "ollama"):
            up = name.upper()
            cap = s.caps[name]
            cap.per_minute = _int(f"{up}_RPM_CAP", cap.per_minute)
            cap.per_day = _int(f"{up}_DAILY_CAP", cap.per_day)
        lim = s.limits
        lim.messages_per_minute = _int("AGORA_USER_RPM", lim.messages_per_minute)
        lim.messages_per_day = _int("AGORA_USER_DAILY_MESSAGES", lim.messages_per_day)
        lim.tokens_per_day = _int("AGORA_USER_DAILY_TOKENS", lim.tokens_per_day)
        return s

    @classmethod
    def for_tests(cls, **overrides) -> Settings:
        s = cls(
            database_url="sqlite://",
            secret_key="test-secret",
            dev=True,
            secure_cookies=False,
            demo_model=True,
            admin_emails=["admin@example.com"],
        )
        for k, v in overrides.items():
            setattr(s, k, v)
        return s
