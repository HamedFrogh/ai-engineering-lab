"""Which models are available, and which to try (in order) for one request."""

from __future__ import annotations

import asyncio
import time

import httpx

from .config import Settings
from .providers.base import Model, Provider
from .providers.demo import Demo
from .providers.gemini import Gemini
from .providers.ollama import Ollama
from .providers.openrouter import OpenRouter

AUTO = "auto"
ORDER = {"gemini": 0, "openrouter": 1, "ollama": 2, "demo": 3}


class Catalog:
    def __init__(self, settings: Settings, client: httpx.AsyncClient, providers: list[Provider] | None = None):
        self.settings = settings
        if providers is None:
            providers = []
            if settings.gemini_api_key:
                providers.append(Gemini(client, settings.gemini_api_key, settings.gemini_models, settings.gemini_base))
            if settings.openrouter_api_key:
                providers.append(
                    OpenRouter(
                        client,
                        settings.openrouter_api_key,
                        settings.openrouter_models,
                        settings.openrouter_base,
                        settings.site_name,
                    )
                )
            if settings.ollama_url:
                providers.append(Ollama(client, settings.ollama_url, settings.ollama_models))
            if settings.demo_model:
                providers.append(Demo(client))
        self.providers = {p.name: p for p in providers}
        self._cache: tuple[float, list[Model]] | None = None
        self._lock = asyncio.Lock()

    async def models(self, fresh: bool = False) -> list[Model]:
        async with self._lock:
            if not fresh and self._cache and time.monotonic() - self._cache[0] < 300:
                return self._cache[1]
            lists = await asyncio.gather(*(p.models() for p in self.providers.values()), return_exceptions=True)
            out: list[Model] = []
            for found in lists:
                if isinstance(found, list):
                    out.extend(found)
            out.sort(key=lambda m: (ORDER.get(m.provider, 9), m.label.lower()))
            self._cache = (time.monotonic(), out)
            return out

    def provider(self, model: Model) -> Provider:
        return self.providers[model.provider]

    async def chain(self, wanted: str | None, needs_vision: bool) -> list[Model]:
        """The model the person picked first, then the others that can do the job, best first.

        The demo model is never a fallback for a real one: a made-up answer is worse than an honest error.
        """
        models = await self.models()
        usable = [m for m in models if m.vision or not needs_vision]
        real = [m for m in usable if m.provider != "demo"]
        if wanted and wanted != AUTO:
            first = next((m for m in models if m.id == wanted), None)
            if first is None:
                return []
            if needs_vision and not first.vision:
                return [m for m in real] or [m for m in usable]
            if first.provider == "demo":
                return [first]
            same = [m for m in real if m.provider == first.provider and m.id != first.id]
            other = [m for m in real if m.provider != first.provider]
            return [first, *same, *other]
        return real or usable
