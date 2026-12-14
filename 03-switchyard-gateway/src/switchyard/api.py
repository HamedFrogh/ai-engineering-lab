"""OpenAI-compatible HTTP API. Point any OpenAI SDK at http://host:8000/v1 and use a route as the model."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from .gateway import Gateway
from .types import ChatRequest, GatewayError, GatewayResult


def _bearer(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip() or None
    return None


def _headers(result: GatewayResult) -> dict[str, str]:
    headers = {
        "x-request-id": result.request_id,
        "x-switchyard-route": result.route,
        "x-switchyard-model": result.model,
        "x-switchyard-cache": result.cache,
        "x-switchyard-cost-usd": f"{result.cost_usd:.8f}",
        "x-switchyard-attempts": str(len(result.attempts)),
    }
    if result.complexity:
        headers["x-switchyard-complexity"] = f"{result.complexity.label};score={result.complexity.score}"
    if result.redactions:
        headers["x-switchyard-redacted"] = ",".join(f"{k}={v}" for k, v in sorted(result.redactions.items()))
    return headers


def _body(result: GatewayResult, created: int) -> dict[str, Any]:
    c = result.completion
    billed = result.cache in ("miss", "off")
    return {
        "id": f"chatcmpl-{result.request_id}",
        "object": "chat.completion",
        "created": created,
        "model": c.model,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": c.text}, "finish_reason": c.finish_reason}
        ],
        "usage": {
            "prompt_tokens": c.input_tokens if billed else 0,
            "completion_tokens": c.output_tokens if billed else 0,
            "total_tokens": (c.input_tokens + c.output_tokens) if billed else 0,
        },
        "switchyard": {
            "route": result.route,
            "cache": result.cache,
            "cost_usd": round(result.cost_usd, 8),
            "latency_ms": round(result.latency_s * 1000, 1),
            "attempts": [{"model": a.model, "outcome": a.outcome} for a in result.attempts],
            "complexity": None
            if result.complexity is None
            else {
                "label": result.complexity.label,
                "score": result.complexity.score,
                "reasons": result.complexity.reasons,
            },
            "redacted": result.redactions,
        },
    }


def _stream(result: GatewayResult, created: int) -> Iterator[str]:
    """Server-sent events in the OpenAI chunk format.

    The gateway buffers the upstream answer (it has to, to cache and bill it), then streams it to the
    client in word-sized chunks, so streaming clients work unchanged.
    """
    base = {
        "id": f"chatcmpl-{result.request_id}",
        "object": "chat.completion.chunk",
        "created": created,
        "model": result.model,
    }
    yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": {"role": "assistant"}}]}) + "\n\n"
    words = result.completion.text.split(" ")
    for i, word in enumerate(words):
        piece = word if i == 0 else " " + word
        yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": {"content": piece}}]}) + "\n\n"
    final = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": result.completion.finish_reason}]}
    yield "data: " + json.dumps(final) + "\n\n"
    yield "data: [DONE]\n\n"


def create_app(gateway: Gateway) -> FastAPI:
    app = FastAPI(title="Switchyard", version="0.1.0", description="OpenAI-compatible LLM gateway")
    app.state.gateway = gateway

    @app.exception_handler(GatewayError)
    async def _gateway_error(_: Request, exc: GatewayError) -> JSONResponse:
        headers = {"retry-after": exc.retry_after_header} if exc.retry_after_header else None
        return JSONResponse(exc.to_body(), status_code=exc.status, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        message = f"{where}: {first.get('msg', 'invalid request')}" if where else first.get("msg", "invalid request")
        body = {"error": {"message": message, "type": "invalid_request_error", "code": "invalid_request"}}
        return JSONResponse(body, status_code=400)

    @app.post("/v1/chat/completions")
    def chat_completions(body: ChatRequest, request: Request):
        result = gateway.handle(_bearer(request), body, request_id=request.headers.get("x-request-id"))
        created = int(time.time())
        if body.stream:
            return StreamingResponse(_stream(result, created), media_type="text/event-stream", headers=_headers(result))
        return JSONResponse(_body(result, created), headers=_headers(result))

    @app.get("/v1/models")
    def models(request: Request) -> dict[str, Any]:
        tenant = gateway.authenticate(_bearer(request))
        return {
            "object": "list",
            "data": [{"id": route, "object": "model", "owned_by": "switchyard"} for route in tenant.routes],
        }

    @app.get("/v1/usage")
    def usage(request: Request) -> dict[str, Any]:
        tenant = gateway.authenticate(_bearer(request))
        return gateway.tenant_summary(tenant)

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return gateway.health()

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return gateway.metrics.render()

    return app
