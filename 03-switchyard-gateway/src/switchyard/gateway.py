"""The request pipeline: authenticate, check policy, redact, limit, budget, cache, route, bill, record."""

from __future__ import annotations

import json
import random
import threading
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .cache import ResponseCache
from .clock import Clock, RealClock
from .config import GatewayConfig, TenantConfig
from .limits import BudgetTracker, RateLimiter
from .metrics import Metrics
from .providers import Provider, build_provider
from .redact import redact
from .router import Router
from .tokens import estimate_messages
from .types import ChatMessage, ChatRequest, GatewayError, GatewayResult


@dataclass(frozen=True)
class Features:
    """Switches used by the benchmark's ablation study. Everything is on in normal use."""

    cache: bool = True
    routing: bool = True
    fallback: bool = True
    redaction: bool = True


@dataclass
class TenantUsage:
    requests: int = 0
    errors: Counter[str] = field(default_factory=Counter)
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    saved_usd: float = 0.0


class Gateway:
    def __init__(
        self,
        config: GatewayConfig,
        clock: Clock | None = None,
        providers: dict[str, Provider] | None = None,
        features: Features | None = None,
        ledger_path: str | Path | None = None,
        http_client: httpx.Client | None = None,
        env: dict[str, str] | None = None,
        seed: int = 0,
    ) -> None:
        self.config = config
        self.clock = clock or RealClock()
        self.features = features or Features()
        self.providers = providers or {
            name: build_provider(p, self.clock, env=env, client=http_client) for name, p in config.providers.items()
        }
        self.router = Router(
            config,
            self.providers,
            self.clock,
            rng=random.Random(seed),
            fallback=self.features.fallback,
            routing=self.features.routing,
        )
        self.cache = ResponseCache(
            self.clock, config.cache.ttl_s, config.cache.max_entries, normalized=config.cache.normalized
        )
        self.limiter = RateLimiter(self.clock)
        self.budgets = BudgetTracker(self.clock)
        self.metrics = Metrics()
        self.usage: dict[str, TenantUsage] = {name: TenantUsage() for name in config.tenants}
        self.ledger_path = Path(ledger_path) if ledger_path else None
        self._ledger_lock = threading.Lock()

    # ------------------------------------------------------------------ helpers

    def authenticate(self, api_key: str | None) -> TenantConfig:
        if not api_key:
            raise GatewayError(401, "missing_api_key", "send your key as 'Authorization: Bearer <key>'")
        tenant = self.config.tenant_for_key(api_key)
        if tenant is None:
            raise GatewayError(401, "invalid_api_key", "unknown API key")
        return tenant

    def _record(self, row: dict[str, Any]) -> None:
        if not self.ledger_path:
            return
        with self._ledger_lock:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")

    def _fail(self, tenant: str, route: str, request_id: str, started: float, error: GatewayError) -> None:
        self.usage[tenant].errors[error.code] += 1
        self.metrics.inc(
            "switchyard_requests_total", tenant=tenant, route=route, model="none", outcome=error.code, cache="none"
        )
        for attempt in error.attempts:
            self.metrics.inc("switchyard_upstream_attempts_total", model=attempt.model, outcome=attempt.outcome)
        self._refresh_breaker_gauges()
        self._record(
            {
                "ts": started,
                "request_id": request_id,
                "tenant": tenant,
                "route": route,
                "status": error.status,
                "error": error.code,
                "attempts": [a.__dict__ for a in error.attempts],
            }
        )

    def _refresh_breaker_gauges(self) -> None:
        for name, breaker in self.router.breakers.items():
            self.metrics.set("switchyard_circuit_open", 0.0 if breaker.state == "closed" else 1.0, model=name)

    # ------------------------------------------------------------------ pipeline

    def handle(self, api_key: str | None, request: ChatRequest, request_id: str | None = None) -> GatewayResult:
        tenant = self.authenticate(api_key)
        request_id = request_id or f"req_{uuid.uuid4().hex[:16]}"
        started = self.clock.time()
        route_label = request.model
        try:
            result = self._handle(tenant, request, request_id, started)
        except GatewayError as error:
            self._fail(tenant.name, route_label, request_id, started, error)
            raise
        return result

    def _handle(self, tenant: TenantConfig, request: ChatRequest, request_id: str, started: float) -> GatewayResult:
        usage = self.usage[tenant.name]
        usage.requests += 1

        # 1. Policy: the tenant may only use its own routes.
        if request.model not in tenant.routes:
            raise GatewayError(403, "route_not_allowed", f"route {request.model!r} is not enabled for this key")

        # 2. Redact before anything is cached, logged or sent upstream.
        messages = list(request.messages)
        redactions: Counter[str] = Counter()
        if tenant.redact_pii and self.features.redaction:
            cleaned = []
            for message in messages:
                text, found = redact(message.content)
                redactions.update(found)
                cleaned.append(ChatMessage(role=message.role, content=text))
            messages = cleaned
        for kind, n in redactions.items():
            self.metrics.inc("switchyard_redactions_total", n, tenant=tenant.name, kind=kind)

        # 3. Size limits and rate limits (requests and tokens per minute).
        input_estimate = estimate_messages(messages)
        if input_estimate > tenant.max_input_tokens:
            raise GatewayError(
                400, "input_too_long", f"~{input_estimate} input tokens, limit is {tenant.max_input_tokens}"
            )
        max_tokens = request.max_tokens or self.config.default_max_tokens
        self.limiter.check(tenant.name, tenant.requests_per_minute, tenant.tokens_per_minute, input_estimate)

        # 4. Pick the route (and, for "auto", explain why).
        route, chain, complexity = self.router.resolve(request.model, messages)
        params = {"route": route, "temperature": request.temperature or 0.0, "max_tokens": max_tokens}

        # 5. Cache: same tenant, same route, deterministic requests only.
        cacheable = (
            self.features.cache
            and self.config.cache.enabled
            and tenant.cache
            and (request.temperature or 0.0) <= self.config.cache.max_temperature
        )
        if cacheable:
            entry, kind = self.cache.get(tenant.name, messages, params)
            if entry:
                usage.cache_hits += 1
                saved = self.config.models[entry.completion.model].cost(
                    entry.completion.input_tokens, entry.completion.output_tokens
                )
                usage.saved_usd += saved
                self.metrics.inc("switchyard_cost_saved_usd_total", saved, tenant=tenant.name)
                return self._finish(
                    tenant,
                    request_id,
                    route,
                    entry.completion,
                    kind,
                    0.0,
                    started,
                    [],
                    redactions,
                    complexity,
                    cache_tag=entry.tag,
                )

        # 6. Budget: reserve the worst case for the dearest model on the route, settle afterwards.
        worst = max(m.cost(input_estimate, min(max_tokens, m.max_output_tokens)) for m in chain)
        reservation = self.budgets.reserve(tenant.name, worst * self.config.budget_margin, tenant.monthly_budget_usd)

        # 7. Call upstream with retries, fallbacks and circuit breakers.
        deadline = started + self.config.retry.request_timeout_s
        try:
            completion, model, attempts = self.router.complete(
                chain, messages, request.temperature, max_tokens, deadline
            )
        except GatewayError:
            self.budgets.release(reservation)
            raise
        cost = model.cost(completion.input_tokens, completion.output_tokens)
        self.budgets.settle(reservation, cost)

        if cacheable and completion.finish_reason == "stop":
            self.cache.put(
                tenant.name, messages, params, completion, tag={"tenant": tenant.name, "request_id": request_id}
            )
        cache_state = "miss" if cacheable else "off"
        return self._finish(
            tenant, request_id, route, completion, cache_state, cost, started, attempts, redactions, complexity
        )

    def _finish(
        self,
        tenant: TenantConfig,
        request_id: str,
        route: str,
        completion,
        cache: str,
        cost: float,
        started: float,
        attempts,
        redactions: Counter[str],
        complexity,
        cache_tag: dict[str, Any] | None = None,
    ) -> GatewayResult:
        latency = self.clock.time() - started
        usage = self.usage[tenant.name]
        billed_in = 0 if cache in ("exact", "normalized") else completion.input_tokens
        billed_out = 0 if cache in ("exact", "normalized") else completion.output_tokens
        usage.input_tokens += billed_in
        usage.output_tokens += billed_out
        usage.cost_usd += cost

        m = self.metrics
        m.inc(
            "switchyard_requests_total",
            tenant=tenant.name,
            route=route,
            model=completion.model,
            outcome="ok",
            cache=cache,
        )
        if billed_in or billed_out:
            m.inc("switchyard_tokens_total", billed_in, tenant=tenant.name, model=completion.model, direction="input")
            m.inc("switchyard_tokens_total", billed_out, tenant=tenant.name, model=completion.model, direction="output")
        m.inc("switchyard_cost_usd_total", cost, tenant=tenant.name, model=completion.model)
        m.observe("switchyard_request_latency_seconds", latency, route=route)
        for attempt in attempts:
            m.inc("switchyard_upstream_attempts_total", model=attempt.model, outcome=attempt.outcome)
        self._refresh_breaker_gauges()

        result = GatewayResult(
            request_id=request_id,
            tenant=tenant.name,
            route=route,
            completion=completion,
            cache=cache,
            cost_usd=cost,
            latency_s=latency,
            attempts=list(attempts),
            redactions=dict(redactions),
            complexity=complexity,
            cache_source=cache_tag,
        )
        self._record(
            {
                "ts": started,
                "request_id": request_id,
                "tenant": tenant.name,
                "route": route,
                "model": completion.model,
                "status": 200,
                "cache": cache,
                "input_tokens": billed_in,
                "output_tokens": billed_out,
                "cost_usd": round(cost, 8),
                "latency_s": round(latency, 4),
                "attempts": [a.__dict__ for a in attempts],
                "redactions": dict(redactions),
                "complexity": None if complexity is None else complexity.__dict__,
            }
        )
        return result

    # ------------------------------------------------------------------ reporting

    def tenant_summary(self, tenant: TenantConfig) -> dict[str, Any]:
        usage = self.usage[tenant.name]
        spent = self.budgets.spent_this_period(tenant.name)
        return {
            "tenant": tenant.name,
            "period": self.budgets.period(),
            "requests": usage.requests,
            "cache_hits": usage.cache_hits,
            "errors": dict(usage.errors),
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "spent_usd": round(spent, 6),
            "saved_by_cache_usd": round(usage.saved_usd, 6),
            "budget_usd": tenant.monthly_budget_usd,
            "budget_left_usd": round(max(0.0, tenant.monthly_budget_usd - spent), 6),
            "routes": list(tenant.routes),
        }

    def health(self) -> dict[str, Any]:
        breakers = {name: b.state for name, b in self.router.breakers.items()}
        available = [r for r, chain in self.config.routes.items() if any(breakers[m] != "open" for m in chain)]
        if len(available) < len(self.config.routes):
            status = "down" if not available else "partial"
        else:
            status = "ok" if all(s == "closed" for s in breakers.values()) else "degraded"
        return {
            "status": status,  # degraded: some model is being avoided, but every route can still answer
            "routes_available": available,
            "circuits": breakers,
        }
