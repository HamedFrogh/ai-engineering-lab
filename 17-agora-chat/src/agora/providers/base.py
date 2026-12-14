"""What every provider speaks."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx


@dataclass(frozen=True)
class Model:
    id: str  # "provider:name", what the site stores and the browser sends
    provider: str
    name: str  # the provider's own model name
    label: str
    vision: bool = False
    context: int = 32_000  # tokens of history we send at most; free tiers also limit tokens per minute


@dataclass
class ChatMessage:
    role: str  # system | user | assistant
    text: str
    images: list[tuple[str, bytes]] = field(default_factory=list)  # (mime, bytes)


@dataclass
class Delta:
    text: str


@dataclass
class Done:
    tokens_in: int | None = None
    tokens_out: int | None = None
    finish: str = "stop"


class UpstreamError(Exception):
    """A provider call failed. `retryable` means another model may well succeed (rate limit, overload,
    timeout, model gone); otherwise the request itself is the problem."""

    def __init__(self, message: str, status: int | None = None, retryable: bool = True):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


RETRYABLE = {404, 408, 409, 425, 429, 500, 502, 503, 504, 529}


def error_from(status: int, body: str, provider: str) -> UpstreamError:
    detail = body[:300].replace("\n", " ")
    try:
        data = json.loads(body)
        err = data.get("error", data)
        if isinstance(err, dict):
            detail = str(err.get("message") or err)[:300]
        elif isinstance(err, str):
            detail = err[:300]
    except (ValueError, AttributeError):
        pass
    return UpstreamError(f"{provider} answered {status}: {detail}", status=status, retryable=status in RETRYABLE)


async def sse_data(response: httpx.Response) -> AsyncIterator[str]:
    """Yield the data of each server-sent event (joined across multi-line data fields); skip comments."""
    buf: list[str] = []
    async for line in response.aiter_lines():
        if line == "":
            if buf:
                yield "\n".join(buf)
                buf = []
            continue
        if line.startswith(":"):
            continue  # keep-alive comments, e.g. OpenRouter's ": OPENROUTER PROCESSING"
        if line.startswith("data:"):
            buf.append(line[5:].lstrip(" ") if line.startswith("data: ") else line[5:])
    if buf:
        yield "\n".join(buf)


class Provider:
    name = "base"

    def __init__(self, client: httpx.AsyncClient):
        self.client = client

    async def models(self) -> list[Model]:
        raise NotImplementedError

    def stream(self, model: Model, messages: list[ChatMessage], max_tokens: int) -> AsyncIterator[Delta | Done]:
        raise NotImplementedError
