"""Routing: pick a route for "auto" requests, then walk the route's models with retries, backoff,
circuit breakers and a deadline until one answers."""

from __future__ import annotations

import random
import re
from collections.abc import Sequence

from .breaker import CircuitBreaker
from .clock import Clock
from .config import GatewayConfig, ModelConfig
from .providers import Provider
from .tokens import estimate_messages
from .types import Attempt, ChatMessage, Completion, Complexity, GatewayError, ProviderError

REASONING_WORDS = re.compile(
    r"\b(analy[sz]e|compare|trade-?offs?|design|architect\w*|prove|derive|step[- ]by[- ]step|plan|debug|"
    r"refactor|optimi[sz]e|evaluate|critique|implement|why does|root cause|pros and cons|strategy|migrat\w*)\b",
    re.IGNORECASE,
)
CODE_SIGNS = re.compile(r"```|\bdef \w+\(|\bfunction \w*\(|\bclass \w+[:(]|\bSELECT\b.+\bFROM\b|=>|;\s*$", re.M)
LIST_ITEMS = re.compile(r"^\s*(\d+[.)]|[-*])\s+", re.M)


def classify(messages: Sequence[ChatMessage]) -> Complexity:
    """A transparent heuristic: score the prompt and explain the score.

    Cheap and predictable on purpose. A learned router could replace it; the benchmark measures how
    often this one agrees with hand labels, so a replacement has a number to beat.
    """
    text = "\n".join(m.content for m in messages if m.role in ("user", "system", "developer"))
    last = next((m.content for m in reversed(messages) if m.role == "user"), "")
    score = 0
    reasons: list[str] = []
    tokens = estimate_messages(messages)
    if tokens > 400:
        score += 2
        reasons.append(f"long prompt (~{tokens} tokens)")
    elif tokens > 150:
        score += 1
        reasons.append(f"medium prompt (~{tokens} tokens)")
    if CODE_SIGNS.search(text):
        score += 2
        reasons.append("contains code")
    words = sorted({w.lower() for w in REASONING_WORDS.findall(last)})
    if words:
        score += min(2, len(words))
        reasons.append("asks for reasoning: " + ", ".join(words[:3]))
    if len(LIST_ITEMS.findall(last)) >= 3 or last.count("?") >= 3:
        score += 1
        reasons.append("several parts")
    if sum(1 for m in messages if m.role in ("user", "assistant")) > 6:
        score += 1
        reasons.append("long conversation")
    return Complexity(label="complex" if score >= 2 else "simple", score=score, reasons=reasons or ["short, direct"])


class Router:
    def __init__(
        self,
        config: GatewayConfig,
        providers: dict[str, Provider],
        clock: Clock,
        rng: random.Random | None = None,
        fallback: bool = True,
        routing: bool = True,
    ) -> None:
        self.config = config
        self.providers = providers
        self.clock = clock
        self.rng = rng or random.Random(0)
        self.fallback = fallback
        self.routing = routing
        self.breakers = {
            name: CircuitBreaker(config.breaker.failure_threshold, config.breaker.cooldown_s, clock)
            for name in config.models
        }

    def resolve(self, route: str, messages: Sequence[ChatMessage]) -> tuple[str, list[ModelConfig], Complexity | None]:
        complexity = None
        if route == "auto":
            if not self.config.auto:
                raise GatewayError(400, "unknown_route", "route 'auto' is not configured")
            complexity = classify(messages)
            if not self.routing:
                route = self.config.auto.complex  # ablation: always use the strong route
            elif complexity.score >= self.config.auto.threshold:
                route = self.config.auto.complex
            else:
                route = self.config.auto.simple
        if route not in self.config.routes:
            raise GatewayError(400, "unknown_route", f"unknown route {route!r}; use one of {self.config.route_names()}")
        chain = [self.config.models[name] for name in self.config.routes[route]]
        if not self.fallback:
            chain = chain[:1]
        return route, chain, complexity

    def _backoff(self, attempt: int, error: ProviderError) -> float:
        retry = self.config.retry
        delay = min(retry.backoff_max_s, retry.backoff_base_s * (2**attempt))
        delay *= 0.5 + self.rng.random() / 2  # jitter so retries from many clients don't line up
        if error.retry_after is not None:
            delay = max(delay, min(error.retry_after, retry.backoff_max_s))
        return delay

    def complete(
        self,
        chain: Sequence[ModelConfig],
        messages: Sequence[ChatMessage],
        temperature: float | None,
        max_tokens: int,
        deadline: float,
    ) -> tuple[Completion, ModelConfig, list[Attempt]]:
        attempts: list[Attempt] = []
        last_error: ProviderError | None = None
        for model in chain:
            breaker = self.breakers[model.name]
            if not breaker.allow():
                attempts.append(Attempt(model.name, "circuit_open", 0.0, "skipped: circuit open"))
                continue
            provider = self.providers[model.provider]
            out = min(max_tokens, model.max_output_tokens)
            for n in range(self.config.retry.max_attempts_per_model):
                remaining = deadline - self.clock.time()
                if remaining <= 0:
                    breaker.release_probe()
                    raise GatewayError(504, "deadline_exceeded", "no upstream answered in time", attempts=attempts)
                started = self.clock.time()
                try:
                    completion = provider.complete(model, messages, temperature, out, min(model.timeout_s, remaining))
                except ProviderError as error:
                    last_error = error
                    attempts.append(Attempt(model.name, error.kind, self.clock.time() - started, error.message))
                    if error.kind in ProviderError.TRIPS_BREAKER:
                        breaker.record_failure()
                    else:
                        breaker.release_probe()
                    if not error.can_fall_back:
                        raise GatewayError(400, "upstream_rejected", error.message, attempts=attempts) from error
                    last_try = n == self.config.retry.max_attempts_per_model - 1
                    if not error.retryable or last_try or breaker.state != CircuitBreaker.CLOSED:
                        break
                    self.clock.sleep(self._backoff(n, error))
                    continue
                breaker.record_success()
                attempts.append(Attempt(model.name, "ok", self.clock.time() - started))
                return completion, model, attempts
        detail = last_error.message if last_error else "every model's circuit is open"
        raise GatewayError(502, "all_upstreams_failed", f"no upstream could answer: {detail}", attempts=attempts)
