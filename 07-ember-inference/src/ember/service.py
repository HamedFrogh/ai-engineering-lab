"""An OpenAI-style completions endpoint over the engine, with token streaming (server-sent events).

One background thread owns the engine and runs a step whenever there is work; requests from any number of
HTTP clients join the running batch as they arrive.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from .engine import Engine, Sequence
from .model import Model
from .sampling import SamplingParams


class CompletionRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(64, ge=1, le=127)
    temperature: float = Field(0.8, ge=0, le=2)
    top_k: int = Field(0, ge=0)
    seed: int = 0
    stream: bool = False


class EngineLoop:
    def __init__(self, engine: Engine):
        self.engine = engine
        self.cv = threading.Condition()
        self.subs: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self.generated = 0
        threading.Thread(target=self._run, daemon=True, name="ember-engine").start()

    def submit(self, ids: list[int], sp: SamplingParams) -> tuple[Sequence, asyncio.Queue]:
        loop, q = asyncio.get_running_loop(), asyncio.Queue()

        def on_token(seq: Sequence, tok: int) -> None:
            loop.call_soon_threadsafe(q.put_nowait, tok)

        with self.cv:
            seq = self.engine.add_request(ids, sp, on_token)
            self.subs[seq.sid] = (loop, q)
            self.cv.notify()
        return seq, q

    def _run(self) -> None:
        while True:
            with self.cv:
                while not self.engine.has_work():
                    self.cv.wait()
                finished = self.engine.step()
                self.generated = self.engine.stats.decode_tokens
            for seq in finished:
                loop, q = self.subs.pop(seq.sid)
                loop.call_soon_threadsafe(q.put_nowait, None)


def create_app(model: Model | None = None, **engine_kw) -> FastAPI:
    if model is None:
        art = Path(os.environ.get("EMBER_ARTIFACTS", Path(__file__).resolve().parents[2] / "artifacts"))
        model = Model.load(art / "target.npz")
    engine = Engine(model, **{"num_blocks": 256, "max_seqs": 16, **engine_kw})
    runner = EngineLoop(engine)
    app = FastAPI(title="Ember", version="0.1.0")

    @app.get("/healthz")
    def healthz():
        return {
            "status": "ok",
            "model": model.cfg.__dict__,
            "kv_blocks": engine.blocks.num_blocks,
            "block_size": engine.bs,
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        s, b = engine.stats, engine.blocks
        rows = {
            "ember_requests_running": len(engine.running),
            "ember_requests_waiting": len(engine.waiting),
            "ember_kv_blocks_used": b.num_used,
            "ember_kv_blocks_total": b.num_blocks,
            "ember_generated_tokens_total": s.decode_tokens,
            "ember_prefill_tokens_total": s.prefill_tokens,
            "ember_prefix_hit_tokens_total": s.prefix_hit_tokens,
            "ember_preemptions_total": s.preemptions,
            "ember_engine_steps_total": s.steps,
        }
        return "".join(f"{k} {v}\n" for k, v in rows.items())

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        unknown = sorted(set(req.prompt) - set(model.tok.chars))
        if unknown:
            raise HTTPException(400, f"characters not in the model's vocabulary: {''.join(unknown)!r}")
        if len(req.prompt) >= model.cfg.ctx:
            raise HTTPException(400, f"prompt must be shorter than {model.cfg.ctx} characters")
        sp = SamplingParams(req.max_tokens, req.temperature, req.top_k, req.seed)
        t0 = time.perf_counter()
        seq, q = runner.submit(model.tok.encode(req.prompt), sp)
        rid = f"cmpl-{uuid.uuid4().hex[:12]}"

        if req.stream:

            async def events():
                while (tok := await q.get()) is not None:
                    chunk = {
                        "id": rid,
                        "object": "text_completion",
                        "choices": [{"index": 0, "text": model.tok.decode([tok]), "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                done = {
                    "id": rid,
                    "object": "text_completion",
                    "choices": [{"index": 0, "text": "", "finish_reason": seq.finish_reason}],
                }
                yield f"data: {json.dumps(done)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")

        while await q.get() is not None:
            pass
        return {
            "id": rid,
            "object": "text_completion",
            "choices": [{"index": 0, "text": model.tok.decode(seq.output), "finish_reason": seq.finish_reason}],
            "usage": {"prompt_tokens": seq.prompt_len, "completion_tokens": len(seq.output)},
            "timing": {
                "ttft_s": round(seq.first_token_time - seq.arrival, 4),
                "total_s": round(time.perf_counter() - t0, 4),
                "prefix_cache_hit_tokens": seq.prefix_hit_tokens,
            },
        }

    return app
