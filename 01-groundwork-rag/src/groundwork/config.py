"""Runtime settings, read from environment variables and an optional .env file."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODELS = ("gemini-3.8-flash", "gemini-4-hydrogen")


class ConfigError(ValueError):
    """Raised when a setting has an invalid value."""


def load_dotenv(path: str | Path = ".env") -> None:
    """Load KEY=VALUE lines from a .env file without overriding variables already set.

    Kept dependency-free on purpose: it handles comments, blank lines, `export` prefixes
    and single or double quotes, which covers what this project needs.
    """
    file = Path(path)
    if not file.is_file():
        return
    for raw in file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _int(env: Mapping[str, str], name: str, default: int, low: int, high: int) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc
    if not low <= value <= high:
        raise ConfigError(f"{name} must be between {low} and {high}, got {value}")
    return value


def _float(env: Mapping[str, str], name: str, default: float, low: float, high: float) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc
    if not low <= value <= high:
        raise ConfigError(f"{name} must be between {low} and {high}, got {value}")
    return value


@dataclass(frozen=True)
class Settings:
    docs_dir: Path = Path("data/docs")
    index_path: Path = Path(".groundwork/index.json")
    traces_path: Path = Path(".groundwork/traces.jsonl")
    gemini_api_key: str | None = None
    gemini_models: tuple[str, ...] = DEFAULT_MODELS
    embed_model: str | None = None
    top_k: int = 5
    min_coverage: float = 0.5
    chunk_words: int = 160
    chunk_overlap: int = 30
    request_timeout_s: float = 30.0
    admin_token: str | None = None

    @property
    def online(self) -> bool:
        return bool(self.gemini_api_key)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        models = tuple(m.strip() for m in env.get("GEMINI_MODELS", "").split(",") if m.strip())
        chunk_words = _int(env, "GROUNDWORK_CHUNK_WORDS", 160, 40, 2000)
        overlap = _int(env, "GROUNDWORK_CHUNK_OVERLAP", 30, 0, 500)
        if overlap >= chunk_words:
            raise ConfigError("GROUNDWORK_CHUNK_OVERLAP must be smaller than GROUNDWORK_CHUNK_WORDS")
        return cls(
            docs_dir=Path(env.get("GROUNDWORK_DOCS") or "data/docs"),
            index_path=Path(env.get("GROUNDWORK_INDEX") or ".groundwork/index.json"),
            traces_path=Path(env.get("GROUNDWORK_TRACES") or ".groundwork/traces.jsonl"),
            gemini_api_key=(env.get("GEMINI_API_KEY") or "").strip() or None,
            gemini_models=models or DEFAULT_MODELS,
            embed_model=(env.get("GROUNDWORK_EMBED_MODEL") or "").strip() or None,
            top_k=_int(env, "GROUNDWORK_TOP_K", 5, 1, 50),
            min_coverage=_float(env, "GROUNDWORK_MIN_COVERAGE", 0.5, 0.0, 1.0),
            chunk_words=chunk_words,
            chunk_overlap=overlap,
            request_timeout_s=_float(env, "GROUNDWORK_TIMEOUT_S", 30.0, 1.0, 600.0),
            admin_token=(env.get("GROUNDWORK_ADMIN_TOKEN") or "").strip() or None,
        )
