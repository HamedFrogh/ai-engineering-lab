"""Models running on your own machine or server with Ollama (free, no limits but your hardware)."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator

import httpx

from .base import ChatMessage, Delta, Done, Model, Provider, UpstreamError, error_from

VISION_HINTS = ("llava", "vision", "moondream", "bakllava", "gemma3", "qwen2.5vl", "qwen2-vl", "minicpm-v", "llama4")


class Ollama(Provider):
    name = "ollama"

    def __init__(self, client: httpx.AsyncClient, url: str, models: list[str]):
        super().__init__(client)
        self.url = url.rstrip("/")
        self.fixed = models

    def _model(self, name: str) -> Model:
        vision = any(h in name.lower() for h in VISION_HINTS)
        return Model(f"ollama:{name}", "ollama", name, f"Local · {name}", vision=vision, context=8_000)

    async def models(self) -> list[Model]:
        if self.fixed:
            return [self._model(n) for n in self.fixed]
        try:
            r = await self.client.get(f"{self.url}/api/tags", timeout=5)
            r.raise_for_status()
            return [self._model(m["name"]) for m in r.json().get("models", [])]
        except (httpx.HTTPError, ValueError, KeyError):
            return []

    async def stream(self, model: Model, messages: list[ChatMessage], max_tokens: int) -> AsyncIterator[Delta | Done]:
        msgs = []
        for m in messages:
            item: dict = {"role": m.role, "content": m.text}
            if m.images:
                item["images"] = [base64.b64encode(d).decode() for _, d in m.images]
            msgs.append(item)
        body = {"model": model.name, "messages": msgs, "stream": True, "options": {"num_predict": max_tokens}}
        tokens_in = tokens_out = None
        finish = "stop"
        async with self.client.stream("POST", f"{self.url}/api/chat", json=body) as r:
            if r.status_code != 200:
                raise error_from(r.status_code, (await r.aread()).decode(errors="replace"), "Ollama")
            async for line in r.aiter_lines():
                if not line.strip():
                    continue
                try:
                    chunk = json.loads(line)
                except ValueError as e:
                    raise UpstreamError("Ollama sent something that isn't JSON") from e
                if chunk.get("error"):
                    raise UpstreamError(f"Ollama: {chunk['error']}")
                text = (chunk.get("message") or {}).get("content")
                if text:
                    yield Delta(text)
                if chunk.get("done"):
                    tokens_in = chunk.get("prompt_eval_count")
                    tokens_out = chunk.get("eval_count")
                    finish = chunk.get("done_reason") or "stop"
                    break
        yield Done(tokens_in, tokens_out, finish)
