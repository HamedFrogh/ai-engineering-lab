"""Google Gemini over its REST API (free tier with a key from Google AI Studio)."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator

import httpx

from .base import ChatMessage, Delta, Done, Model, Provider, UpstreamError, error_from, sse_data


class Gemini(Provider):
    name = "gemini"

    def __init__(self, client: httpx.AsyncClient, api_key: str, models: list[str], base: str):
        super().__init__(client)
        self.api_key = api_key
        self.names = models
        self.base = base.rstrip("/")

    async def models(self) -> list[Model]:
        return [Model(f"gemini:{n}", "gemini", n, f"Gemini · {n}", vision=True, context=32_000) for n in self.names]

    @staticmethod
    def body(messages: list[ChatMessage], max_tokens: int) -> dict:
        system = "\n\n".join(m.text for m in messages if m.role == "system")
        contents = []
        for m in messages:
            if m.role == "system":
                continue
            parts: list[dict] = []
            for mime, data in m.images:
                parts.append({"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode()}})
            if m.text or not parts:
                parts.append({"text": m.text})
            role = "model" if m.role == "assistant" else "user"
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].extend(parts)  # Gemini wants turns to alternate
            else:
                contents.append({"role": role, "parts": parts})
        body: dict = {"contents": contents, "generationConfig": {"maxOutputTokens": max_tokens}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return body

    async def stream(self, model: Model, messages: list[ChatMessage], max_tokens: int) -> AsyncIterator[Delta | Done]:
        url = f"{self.base}/v1beta/models/{model.name}:streamGenerateContent?alt=sse"
        headers = {"x-goog-api-key": self.api_key, "content-type": "application/json"}
        tokens_in = tokens_out = None
        finish = "stop"
        async with self.client.stream("POST", url, headers=headers, json=self.body(messages, max_tokens)) as r:
            if r.status_code != 200:
                raise error_from(r.status_code, (await r.aread()).decode(errors="replace"), "Gemini")
            async for data in sse_data(r):
                try:
                    chunk = json.loads(data)
                except ValueError as e:
                    raise UpstreamError("Gemini sent something that isn't JSON") from e
                if "error" in chunk:
                    err = chunk["error"]
                    raise UpstreamError(f"Gemini: {err.get('message', err)}", status=err.get("code"))
                block = (chunk.get("promptFeedback") or {}).get("blockReason")
                if block:
                    yield Delta(f"The model declined to answer this ({block.lower().replace('_', ' ')}).")
                    finish = "blocked"
                for cand in chunk.get("candidates") or []:
                    for part in (cand.get("content") or {}).get("parts") or []:
                        if part.get("text") and not part.get("thought"):
                            yield Delta(part["text"])
                    reason = cand.get("finishReason")
                    if reason and reason not in ("STOP", "FINISH_REASON_UNSPECIFIED"):
                        finish = reason.lower()
                meta = chunk.get("usageMetadata") or {}
                tokens_in = meta.get("promptTokenCount", tokens_in)
                tokens_out = meta.get("candidatesTokenCount", tokens_out)
        yield Done(tokens_in, tokens_out, finish)
