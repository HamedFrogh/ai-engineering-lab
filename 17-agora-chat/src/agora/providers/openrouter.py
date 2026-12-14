"""OpenRouter's free models (ids ending in ":free"), through its OpenAI-compatible API."""

from __future__ import annotations

import base64
import json
import time
from collections.abc import AsyncIterator

import httpx

from .base import ChatMessage, Delta, Done, Model, Provider, UpstreamError, error_from, sse_data


def _is_free(m: dict) -> bool:
    if str(m.get("id", "")).endswith(":free"):
        return True
    p = m.get("pricing") or {}
    try:
        return float(p.get("prompt", 1)) == 0 and float(p.get("completion", 1)) == 0
    except (TypeError, ValueError):
        return False


class OpenRouter(Provider):
    name = "openrouter"

    def __init__(self, client: httpx.AsyncClient, api_key: str, models: list[str], base: str, site_name: str):
        super().__init__(client)
        self.api_key = api_key
        self.fixed = models
        self.base = base.rstrip("/")
        self.site_name = site_name
        self._cache: tuple[float, list[Model]] | None = None

    async def models(self) -> list[Model]:
        if self.fixed:
            return [Model(f"openrouter:{n}", "openrouter", n, f"OpenRouter · {n}", vision=False) for n in self.fixed]
        if self._cache and time.monotonic() - self._cache[0] < 3600:
            return self._cache[1]
        try:
            r = await self.client.get(f"{self.base}/models", timeout=15)
            r.raise_for_status()
            rows = r.json().get("data", [])
        except (httpx.HTTPError, ValueError):
            return self._cache[1] if self._cache else []
        out = []
        for m in rows:
            if not _is_free(m) or "router" in m["id"]:
                continue
            arch = m.get("architecture") or {}
            vision = "image" in (arch.get("input_modalities") or [])
            out.append(
                Model(
                    f"openrouter:{m['id']}",
                    "openrouter",
                    m["id"],
                    f"OpenRouter · {m.get('name') or m['id']}",
                    vision=vision,
                    context=min(int(m.get("context_length") or 32_000), 32_000),
                )
            )
        out.sort(key=lambda x: x.label.lower())
        self._cache = (time.monotonic(), out)
        return out

    @staticmethod
    def body(model: Model, messages: list[ChatMessage], max_tokens: int) -> dict:
        msgs = []
        for m in messages:
            if m.images:
                content: list[dict] = [{"type": "text", "text": m.text}]
                for mime, data in m.images:
                    url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
                    content.append({"type": "image_url", "image_url": {"url": url}})
                msgs.append({"role": m.role, "content": content})
            else:
                msgs.append({"role": m.role, "content": m.text})
        return {"model": model.name, "messages": msgs, "stream": True, "max_tokens": max_tokens}

    async def stream(self, model: Model, messages: list[ChatMessage], max_tokens: int) -> AsyncIterator[Delta | Done]:
        headers = {"authorization": f"Bearer {self.api_key}", "x-title": self.site_name}
        tokens_in = tokens_out = None
        finish = "stop"
        body = self.body(model, messages, max_tokens)
        async with self.client.stream("POST", f"{self.base}/chat/completions", headers=headers, json=body) as r:
            if r.status_code != 200:
                raise error_from(r.status_code, (await r.aread()).decode(errors="replace"), "OpenRouter")
            async for data in sse_data(r):
                if data.strip() == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError as e:
                    raise UpstreamError("OpenRouter sent something that isn't JSON") from e
                if "error" in chunk:
                    err = chunk["error"]
                    code = err.get("code") if isinstance(err, dict) else None
                    msg = err.get("message", err) if isinstance(err, dict) else err
                    status = code if isinstance(code, int) else None
                    raise UpstreamError(f"OpenRouter: {msg}", status=status)
                for choice in chunk.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content")
                    if text:
                        yield Delta(text)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                u = chunk.get("usage") or {}
                tokens_in = u.get("prompt_tokens", tokens_in)
                tokens_out = u.get("completion_tokens", tokens_out)
        yield Done(tokens_in, tokens_out, finish)
