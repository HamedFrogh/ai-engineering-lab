"""An OpenAI-style completions API where ``model`` picks a LoRA adapter on one shared base.

Requests that arrive within a few milliseconds of each other are decoded together in one batch, even when
they ask for different adapters: each row applies its own low-rank update on the shared frozen weights.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from queue import Empty, Queue

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from . import decode
from .model import softmax
from .report import load_pool


class CompletionRequest(BaseModel):
    model: str = "base"
    prompt: str = Field(min_length=1, max_length=100)
    max_tokens: int = Field(16, ge=1, le=64)
    temperature: float = Field(0.0, ge=0, le=2)
    seed: int = 0
    stop: str | None = "\n"


class Batcher:
    def __init__(self, pool, model, window_ms: float = 5.0, max_batch: int = 32):
        self.pool, self.model = pool, model
        self.window, self.max_batch = window_ms / 1000, max_batch
        self.q: Queue = Queue()
        self.batches = 0
        self.requests = 0
        self.tokens = 0
        self.rows_per_batch: list[int] = []
        threading.Thread(target=self._run, daemon=True, name="tailor-batcher").start()

    def submit(self, req: CompletionRequest, loop, fut) -> None:
        self.q.put((req, loop, fut))

    def _run(self) -> None:
        while True:
            items = [self.q.get()]
            deadline = time.perf_counter() + self.window
            while len(items) < self.max_batch:
                left = deadline - time.perf_counter()
                if left <= 0:
                    break
                try:
                    items.append(self.q.get(timeout=left))
                except Empty:
                    break
            try:
                outs = self._decode([r for r, _, _ in items])
                for (_, loop, fut), out in zip(items, outs, strict=False):
                    loop.call_soon_threadsafe(fut.set_result, out)
            except Exception as e:  # pragma: no cover - surfaced to every waiting request
                for _, loop, fut in items:
                    loop.call_soon_threadsafe(fut.set_exception, e)

    def _decode(self, reqs: list[CompletionRequest]) -> list[list[int]]:
        tok = self.model.tok
        names = [None if r.model == "base" else r.model for r in reqs]
        ids = self.pool.slot_ids(names)
        rngs = [np.random.default_rng(r.seed) for r in reqs]
        new = max(r.max_tokens for r in reqs)

        def pick(logits, rows):
            out = np.empty(len(rows), np.int64)
            for a, r in enumerate(rows):
                t = reqs[r].temperature
                if t == 0:
                    out[a] = logits[a].argmax()
                else:
                    pr = softmax(logits[a] / t)
                    out[a] = min(int((pr.cumsum() < rngs[r].random()).sum()), len(pr) - 1)
            return out

        gen = decode.run(
            self.pool.base,
            self.model.cfg,
            [tok.encode(r.prompt) for r in reqs],
            new,
            pick,
            lambda rows: self.pool.delta(ids[rows]),
        )
        res = []
        for r, g in zip(reqs, gen, strict=False):
            g = g[: r.max_tokens]
            if r.stop and r.stop in tok.chars:
                sid = tok.chars.index(r.stop)
                if sid in g:
                    g = g[: g.index(sid)]
            res.append(g)
        self.batches += 1
        self.requests += len(reqs)
        self.tokens += sum(len(g) for g in res)
        self.rows_per_batch.append(len(reqs))
        return res


def create_app(window_ms: float = 5.0) -> FastAPI:
    pool, model = load_pool()
    batcher = Batcher(pool, model, window_ms)
    app = FastAPI(title="Tailor", version="0.1.0")

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "adapters": pool.names()}

    @app.get("/v1/models")
    def models():
        data = [{"id": "base", "object": "model"}]
        for n in pool.names():
            ad, lc = pool.adapters[n]
            data.append(
                {"id": n, "object": "model", "rank": lc.rank, "adapter_params": sum(v.size for v in ad.values())}
            )
        return {"object": "list", "data": data}

    @app.post("/v1/completions")
    async def complete(req: CompletionRequest):
        if req.model != "base" and req.model not in pool.adapters:
            raise HTTPException(404, f"unknown model {req.model!r}; see /v1/models")
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        batcher.submit(req, loop, fut)
        ids = await fut
        text = "".join(model.tok.chars[i] for i in ids)
        return {
            "id": f"cmpl-{uuid.uuid4().hex[:12]}",
            "object": "text_completion",
            "model": req.model,
            "choices": [{"index": 0, "text": text, "finish_reason": "stop" if len(ids) < req.max_tokens else "length"}],
            "usage": {"prompt_tokens": len(model.tok.encode(req.prompt)), "completion_tokens": len(ids)},
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        rows = batcher.rows_per_batch
        return (
            f"tailor_requests_total {batcher.requests}\n"
            f"tailor_batches_total {batcher.batches}\n"
            f"tailor_generated_tokens_total {batcher.tokens}\n"
            f"tailor_max_rows_per_batch {max(rows) if rows else 0}\n"
            f"tailor_adapters_loaded {len(pool.adapters)}\n"
        )

    return app
