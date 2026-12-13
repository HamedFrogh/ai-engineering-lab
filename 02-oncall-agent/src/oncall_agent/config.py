"""Settings from environment variables or a git-ignored .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODELS = "gemini-3.8-flash,gemini-4-hydrogen"


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader. Real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    gemini_models: tuple[str, ...]
    home: Path
    approver_token: str

    @property
    def runs_dir(self) -> Path:
        return self.home / "runs"

    @property
    def trace_path(self) -> Path:
        return self.home / "traces.jsonl"

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        models = tuple(m.strip() for m in os.environ.get("GEMINI_MODELS", DEFAULT_MODELS).split(",") if m.strip())
        if not models:
            raise ValueError("GEMINI_MODELS is set but lists no models")
        return cls(
            gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip(),
            gemini_models=models,
            home=Path(os.environ.get("ONCALL_HOME", ".oncall")),
            approver_token=os.environ.get("ONCALL_APPROVER_TOKEN", "").strip(),
        )


def make_model(settings: Settings, offline: bool = False):
    """Gemini when a key is set, otherwise the offline planner."""
    from .models import GeminiModel, HeuristicPlanner

    if offline or not settings.gemini_api_key:
        return HeuristicPlanner()
    return GeminiModel(settings.gemini_api_key, settings.gemini_models)
