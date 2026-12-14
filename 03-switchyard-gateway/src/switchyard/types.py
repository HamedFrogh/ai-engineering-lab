"""Request, response and error types shared across the gateway."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["system", "developer", "user", "assistant"]
    content: str

    @field_validator("content", mode="before")
    @classmethod
    def _flatten_parts(cls, value: Any) -> Any:
        """Accept OpenAI-style content parts ([{"type": "text", "text": ...}]) and keep the text."""
        if isinstance(value, list):
            texts = []
            for part in value:
                if isinstance(part, dict) and part.get("type") == "text":
                    texts.append(str(part.get("text", "")))
                else:
                    raise ValueError("only text content parts are supported")
            return "\n".join(texts)
        if value is None:
            return ""
        return value


class ChatRequest(BaseModel):
    """The subset of the OpenAI chat completions request that Switchyard understands.

    `model` names a route ("auto", "fast", "smart", ...), not a provider model, so clients never
    hard-code a vendor.
    """

    model_config = ConfigDict(extra="ignore")

    model: str = "auto"
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1, le=32_768)
    stream: bool = False
    user: str | None = None


@dataclass
class Completion:
    """What a provider returned."""

    text: str
    input_tokens: int
    output_tokens: int
    model: str
    finish_reason: str = "stop"


@dataclass
class Attempt:
    model: str
    outcome: str  # ok | rate_limited | server | timeout | auth | not_found | bad_request | circuit_open
    latency_s: float = 0.0
    detail: str = ""


@dataclass
class Complexity:
    label: Literal["simple", "complex"]
    score: int
    reasons: list[str] = field(default_factory=list)


@dataclass
class GatewayResult:
    request_id: str
    tenant: str
    route: str
    completion: Completion
    cache: str  # miss | exact | normalized | off
    cost_usd: float
    latency_s: float
    attempts: list[Attempt]
    redactions: dict[str, int]
    complexity: Complexity | None = None
    cache_source: dict[str, Any] | None = None  # for cache hits: which request produced the answer

    @property
    def model(self) -> str:
        return self.completion.model


class GatewayError(Exception):
    """An error the API turns into an OpenAI-style error response."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        retry_after: float | None = None,
        attempts: list[Attempt] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retry_after = retry_after
        self.attempts = attempts or []

    @property
    def retry_after_header(self) -> str | None:
        return None if self.retry_after is None else str(max(1, math.ceil(self.retry_after)))

    def to_body(self) -> dict[str, Any]:
        kind = "invalid_request_error" if self.status < 500 else "upstream_error"
        if self.status == 429:
            kind = "rate_limit_error"
        if self.status in (401, 403):
            kind = "authentication_error"
        return {"error": {"message": self.message, "type": kind, "code": self.code}}


class ProviderError(Exception):
    """A failed upstream call, classified so the router knows whether to retry, fall back or stop."""

    RETRYABLE = frozenset({"rate_limited", "server", "timeout"})
    # Errors that mean "this provider is unhealthy" (rate limits mean it is healthy but busy).
    TRIPS_BREAKER = frozenset({"server", "timeout", "auth"})

    def __init__(self, kind: str, message: str, status: int | None = None, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status = status
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        return self.kind in self.RETRYABLE

    @property
    def can_fall_back(self) -> bool:
        # A malformed request fails the same way everywhere; anything else might work on another model.
        return self.kind != "bad_request"
