"""Upstream providers: a simulated one for offline use and tests, Gemini, and any OpenAI-compatible server.

Every provider turns its own failures into a ProviderError with a kind the router understands:
rate_limited, server, timeout, auth, not_found or bad_request.
"""

from __future__ import annotations

import hashlib
import os
import random
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from .clock import Clock
from .config import ModelConfig, ProviderConfig
from .tokens import estimate_messages
from .types import ChatMessage, Completion, ProviderError


class Provider(Protocol):
    name: str

    def complete(
        self,
        model: ModelConfig,
        messages: Sequence[ChatMessage],
        temperature: float | None,
        max_tokens: int,
        timeout_s: float,
    ) -> Completion: ...


def classify_status(status: int) -> str:
    if status == 429:
        return "rate_limited"
    if status in (401, 403):
        return "auth"
    if status == 404:
        return "not_found"
    if status in (408, 504):
        return "timeout"
    if status >= 500:
        return "server"
    return "bad_request"


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:200] or f"HTTP {response.status_code}"
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return str(error.get("message", error))[:200]
    return str(body)[:200]


@dataclass
class Outage:
    """The provider returns 503 for every call between start and end (clock seconds)."""

    start: float
    end: float


@dataclass
class MockProvider:
    """A deterministic simulated provider.

    Answers, token counts and latency depend only on the prompt and the model's mock_* options, so a
    benchmark is reproducible. Faults (outages, random 429s) are injected on purpose. Every prompt the
    provider receives is recorded, which lets tests prove that PII never left the gateway.
    """

    name: str
    clock: Clock
    seed: int = 0
    rate_limit_prob: float = 0.0
    outages: list[Outage] = field(default_factory=list)
    received: list[str] = field(default_factory=list)
    calls: int = 0

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self._lock = threading.Lock()

    def expected_output_tokens(self, model: ModelConfig, messages: Sequence[ChatMessage], max_tokens: int) -> int:
        base = int(model.options.get("mock_output_tokens", 100))
        prompt = "\n".join(m.content for m in messages)
        jitter = int(hashlib.sha256(prompt.encode()).hexdigest()[:4], 16) % max(1, base // 2)
        # Longer prompts get longer answers, as with real models.
        length_bonus = min(base, len(prompt) // 40)
        return max(1, min(max_tokens, base + jitter + length_bonus))

    def complete(
        self,
        model: ModelConfig,
        messages: Sequence[ChatMessage],
        temperature: float | None,
        max_tokens: int,
        timeout_s: float,
    ) -> Completion:
        now = self.clock.time()
        with self._lock:
            self.calls += 1
            self.received.append("\n".join(m.content for m in messages))
            roll = self._rng.random()
        if any(o.start <= now < o.end for o in self.outages):
            self.clock.sleep(0.05)
            raise ProviderError("server", f"{self.name}: 503 service unavailable (simulated outage)", status=503)
        if roll < self.rate_limit_prob:
            self.clock.sleep(0.02)
            raise ProviderError("rate_limited", f"{self.name}: 429 too many requests", status=429, retry_after=0.5)

        output_tokens = self.expected_output_tokens(model, messages, max_tokens)
        latency = float(model.options.get("mock_latency_s", 0.2)) + output_tokens * float(
            model.options.get("mock_latency_per_token_s", 0.005)
        )
        if latency > timeout_s:
            self.clock.sleep(timeout_s)
            raise ProviderError("timeout", f"{self.name}: no response within {timeout_s:.1f}s")
        self.clock.sleep(latency)
        question = next((m.content for m in reversed(messages) if m.role == "user"), "")
        text = f"[{model.name}] Simulated answer to: {question[:80]}"
        return Completion(
            text=text,
            input_tokens=estimate_messages(messages),
            output_tokens=output_tokens,
            model=model.name,
            finish_reason="length" if output_tokens >= max_tokens else "stop",
        )


class GeminiProvider:
    """Google Gemini through the REST generateContent endpoint."""

    def __init__(
        self,
        name: str,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        client: httpx.Client | None = None,
    ) -> None:
        self.name = name
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.Client()

    def complete(
        self,
        model: ModelConfig,
        messages: Sequence[ChatMessage],
        temperature: float | None,
        max_tokens: int,
        timeout_s: float,
    ) -> Completion:
        if not self.api_key:
            raise ProviderError("auth", f"{self.name}: no API key configured")
        system = "\n\n".join(m.content for m in messages if m.role in ("system", "developer"))
        contents = [
            {"role": "model" if m.role == "assistant" else "user", "parts": [{"text": m.content}]}
            for m in messages
            if m.role in ("user", "assistant")
        ]
        body: dict[str, Any] = {"contents": contents, "generationConfig": {"maxOutputTokens": max_tokens}}
        if temperature is not None:
            body["generationConfig"]["temperature"] = temperature
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        url = f"{self.base_url}/models/{model.upstream}:generateContent"
        try:
            response = self.client.post(url, json=body, headers={"x-goog-api-key": self.api_key}, timeout=timeout_s)
        except httpx.TimeoutException as exc:
            raise ProviderError("timeout", f"{self.name}: timed out after {timeout_s:.1f}s") from exc
        except httpx.HTTPError as exc:
            raise ProviderError("server", f"{self.name}: {type(exc).__name__}") from exc
        if response.status_code != 200:
            raise ProviderError(
                classify_status(response.status_code),
                f"{self.name}: HTTP {response.status_code}: {_error_message(response)}",
                status=response.status_code,
                retry_after=_retry_after(response),
            )
        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
            raise ProviderError("bad_request", f"{self.name}: prompt blocked ({reason})", status=200)
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = data.get("usageMetadata") or {}
        finish = str(candidate.get("finishReason", "STOP")).lower()
        return Completion(
            text=text,
            input_tokens=int(usage.get("promptTokenCount") or estimate_messages(messages)),
            output_tokens=int(usage.get("candidatesTokenCount") or 0)
            + int(usage.get("thoughtsTokenCount") or 0),  # thinking tokens are billed as output
            model=model.name,
            finish_reason="length" if finish == "max_tokens" else "stop",
        )


class OpenAICompatibleProvider:
    """Any server speaking the OpenAI chat completions API: OpenAI, vLLM, Ollama, LM Studio, llama.cpp."""

    def __init__(self, name: str, base_url: str, api_key: str = "", client: httpx.Client | None = None) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.client = client or httpx.Client()

    def complete(
        self,
        model: ModelConfig,
        messages: Sequence[ChatMessage],
        temperature: float | None,
        max_tokens: int,
        timeout_s: float,
    ) -> Completion:
        body: dict[str, Any] = {
            "model": model.upstream,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            body["temperature"] = temperature
        headers = {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            response = self.client.post(
                f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=timeout_s
            )
        except httpx.TimeoutException as exc:
            raise ProviderError("timeout", f"{self.name}: timed out after {timeout_s:.1f}s") from exc
        except httpx.HTTPError as exc:
            raise ProviderError("server", f"{self.name}: {type(exc).__name__}") from exc
        if response.status_code != 200:
            raise ProviderError(
                classify_status(response.status_code),
                f"{self.name}: HTTP {response.status_code}: {_error_message(response)}",
                status=response.status_code,
                retry_after=_retry_after(response),
            )
        data = response.json()
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        return Completion(
            text=str((choice.get("message") or {}).get("content") or ""),
            input_tokens=int(usage.get("prompt_tokens") or estimate_messages(messages)),
            output_tokens=int(usage.get("completion_tokens") or 0),
            model=model.name,
            finish_reason="length" if choice.get("finish_reason") == "length" else "stop",
        )


def build_provider(
    config: ProviderConfig, clock: Clock, env: dict[str, str] | None = None, client: httpx.Client | None = None
) -> Provider:
    env = dict(os.environ) if env is None else env
    opts = config.options
    if config.type == "mock":
        return MockProvider(
            name=config.name,
            clock=clock,
            seed=int(opts.get("seed", 0)),
            rate_limit_prob=float(opts.get("rate_limit_prob", 0.0)),
        )
    api_key = env.get(str(opts["api_key_env"]), "") if opts.get("api_key_env") else ""
    if config.type == "gemini":
        base = str(opts.get("base_url", "https://generativelanguage.googleapis.com/v1beta"))
        return GeminiProvider(config.name, api_key, base_url=base, client=client)
    if "base_url" not in opts:
        raise ValueError(f"provider {config.name}: openai providers need base_url")
    return OpenAICompatibleProvider(config.name, str(opts["base_url"]), api_key=api_key, client=client)
