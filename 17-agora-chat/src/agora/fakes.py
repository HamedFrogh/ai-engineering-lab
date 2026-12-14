"""A stand-in for Gemini, OpenRouter and Ollama that speaks their real wire formats (server-sent events,
NDJSON), so the adapters, fallback and quotas can be tested end to end without keys or network.

It can be told to fail (429, 500, hang before answering, break mid-answer) and it records every request it
gets, so tests can check what the site really sent: how many requests per provider and when, whether images
went to a model that can't see, and whether any request mixed two people's chats.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import threading
import time
from dataclasses import dataclass, field

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

MARKER = re.compile(r"\bU(\d+)-[a-z0-9]{6}\b")


@dataclass
class Behaviour:
    fail_rate: float = 0.0
    fail_status: int = 429
    hang_rate: float = 0.0  # never sends a first byte (the site's timeout must kick in)
    break_rate: float = 0.0  # stops with an error after a few words
    first_delay: float = 0.03
    word_delay: float = 0.004
    words: int = 40
    down: bool = False


@dataclass
class Seen:
    provider: str
    model: str
    at: float
    chars: int
    images: int
    users: set[int]
    outcome: str = "ok"


@dataclass
class Upstream:
    behaviour: dict[str, Behaviour] = field(
        default_factory=lambda: {"gemini": Behaviour(), "openrouter": Behaviour(), "ollama": Behaviour()}
    )
    vision: dict[str, bool] = field(default_factory=dict)  # model name -> can see images
    seen: list[Seen] = field(default_factory=list)
    seed: int = 17

    def __post_init__(self):
        self._lock = threading.Lock()
        self._rng = random.Random(self.seed)

    def roll(self) -> float:
        with self._lock:
            return self._rng.random()

    def record(self, s: Seen) -> Seen:
        with self._lock:
            self.seen.append(s)
        return s


def answer_words(model: str, text: str, n: int) -> list[str]:
    """Deterministic answer that names the user marker it saw, so the test can check who it answered."""
    markers = MARKER.findall(text)
    mark = MARKER.search(text)
    who = mark.group(0) if mark else "nobody"
    digest = hashlib.sha256(text.encode()).hexdigest()[:8]
    base = f"Answer from {model} for {who} ({digest}, {len(markers)} marks):".split(" ")
    filler = [f"w{i}" for i in range(max(0, n - len(base)))]
    return base + filler


def create_upstream(up: Upstream) -> FastAPI:
    app = FastAPI()

    async def stream_words(provider: str, beh: Behaviour, words: list[str], seen: Seen, fmt):
        await asyncio.sleep(beh.first_delay)
        broke = up.roll() < beh.break_rate
        for i, w in enumerate(words):
            if broke and i == 5:
                seen.outcome = "broke"
                yield fmt(None, error=True)
                return
            yield fmt(w + ("" if i == len(words) - 1 else " "))
            if beh.word_delay:
                await asyncio.sleep(beh.word_delay)
        yield fmt(None, done=len(words))

    def precheck(provider: str, model: str, text: str, images: int):
        beh = up.behaviour[provider]
        users = {int(u) for u in MARKER.findall(text)}
        seen = up.record(Seen(provider, model, time.monotonic(), len(text), images, users))
        if images and not up.vision.get(model, False):
            seen.outcome = "image_to_blind_model"
        if beh.down:
            seen.outcome = "down"
            return seen, beh, JSONResponse({"error": {"message": "down"}}, status_code=503)
        if up.roll() < beh.fail_rate:
            seen.outcome = f"failed_{beh.fail_status}"
            return seen, beh, JSONResponse({"error": {"message": "busy", "code": beh.fail_status}}, beh.fail_status)
        return seen, beh, None

    async def hang_or(beh: Behaviour, seen: Seen):
        if up.roll() < beh.hang_rate:
            seen.outcome = "hung"
            await asyncio.sleep(3600)

    # ---------------------------------------------------------------- Gemini
    @app.post("/gemini/v1beta/models/{model_action}")
    async def gemini(model_action: str, request: Request):
        model = model_action.split(":")[0]
        body = await request.json()
        texts, images = [], 0
        for c in body.get("contents", []):
            for p in c.get("parts", []):
                if "text" in p:
                    texts.append(p["text"])
                if "inline_data" in p:
                    images += 1
        text = "\n".join(texts)
        seen, beh, error = precheck("gemini", model, text, images)
        if error:
            return error
        words = answer_words(model, text, beh.words)

        def fmt(w, done=None, error=False):
            if error:
                return 'data: {"error": {"code": 500, "message": "internal"}}\n\n'
            if done is not None:
                usage = {"promptTokenCount": len(text) // 4, "candidatesTokenCount": done}
                return (
                    "data: " + json.dumps({"candidates": [{"finishReason": "STOP"}], "usageMetadata": usage}) + "\n\n"
                )
            chunk = {"candidates": [{"content": {"role": "model", "parts": [{"text": w}]}}]}
            return "data: " + json.dumps(chunk) + "\n\n"

        async def gen():
            await hang_or(beh, seen)
            async for x in stream_words("gemini", beh, words, seen, fmt):
                yield x

        return StreamingResponse(gen(), media_type="text/event-stream")

    # ---------------------------------------------------------------- OpenRouter
    @app.get("/openrouter/api/v1/models")
    async def or_models():
        rows = []
        for name, vision in up.vision.items():
            if "/" in name:
                rows.append(
                    {
                        "id": name,
                        "name": name.split("/")[-1],
                        "context_length": 32768,
                        "pricing": {"prompt": "0", "completion": "0"},
                        "architecture": {"input_modalities": ["text", "image"] if vision else ["text"]},
                    }
                )
        rows.append({"id": "paid/model", "name": "paid", "pricing": {"prompt": "0.000001", "completion": "0.000002"}})
        return {"data": rows}

    @app.post("/openrouter/api/v1/chat/completions")
    async def or_chat(request: Request):
        body = await request.json()
        texts, images = [], 0
        for m in body.get("messages", []):
            c = m.get("content")
            if isinstance(c, str):
                texts.append(c)
            else:
                for part in c:
                    if part.get("type") == "text":
                        texts.append(part["text"])
                    elif part.get("type") == "image_url":
                        images += 1
        model = body.get("model", "")
        text = "\n".join(texts)
        seen, beh, error = precheck("openrouter", model, text, images)
        if error:
            return error
        words = answer_words(model, text, beh.words)

        def fmt(w, done=None, error=False):
            if error:
                return 'data: {"error": {"code": 502, "message": "provider dropped"}}\n\n'
            if done is not None:
                usage = {"prompt_tokens": len(text) // 4, "completion_tokens": done}
                end = {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage}
                return "data: " + json.dumps(end) + "\n\ndata: [DONE]\n\n"
            return "data: " + json.dumps({"choices": [{"delta": {"content": w}}]}) + "\n\n"

        async def gen():
            yield ": OPENROUTER PROCESSING\n\n"
            await hang_or(beh, seen)
            async for x in stream_words("openrouter", beh, words, seen, fmt):
                yield x

        return StreamingResponse(gen(), media_type="text/event-stream")

    # ---------------------------------------------------------------- Ollama
    @app.get("/ollama/api/tags")
    async def tags():
        return {"models": [{"name": n} for n in up.vision if "/" not in n and not n.startswith("gemini")]}

    @app.post("/ollama/api/chat")
    async def ollama_chat(request: Request):
        body = await request.json()
        text = "\n".join(m.get("content", "") for m in body.get("messages", []))
        images = sum(len(m.get("images", [])) for m in body.get("messages", []))
        model = body.get("model", "")
        seen, beh, error = precheck("ollama", model, text, images)
        if error:
            return error
        words = answer_words(model, text, beh.words)

        def fmt(w, done=None, error=False):
            if error:
                return json.dumps({"error": "model runner stopped"}) + "\n"
            if done is not None:
                return (
                    json.dumps(
                        {"done": True, "done_reason": "stop", "prompt_eval_count": len(text) // 4, "eval_count": done}
                    )
                    + "\n"
                )
            return json.dumps({"message": {"role": "assistant", "content": w}, "done": False}) + "\n"

        async def gen():
            await hang_or(beh, seen)
            async for x in stream_words("ollama", beh, words, seen, fmt):
                yield x

        return StreamingResponse(gen(), media_type="application/x-ndjson")

    return app
