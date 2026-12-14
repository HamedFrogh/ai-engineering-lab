"""A reproducible load test on simulated providers and virtual time.

It replays a few hundred requests from three tenants through the real gateway pipeline while the
primary provider has an outage and both providers throw random 429s, then checks the results against
thresholds. CI fails if any threshold is missed. The same traffic is replayed with features switched
off to show what each one buys (an ablation study).
"""

from __future__ import annotations

import json
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .clock import VirtualClock
from .config import GatewayConfig, load_config
from .gateway import Features, Gateway
from .providers import MockProvider, Outage
from .redact import redact
from .tokens import estimate_messages
from .types import ChatMessage, ChatRequest, GatewayError
from .workload import INTENTS, Intent, long_tail

TENANT_KEYS = {"acme": "sk-demo-acme", "globex": "sk-demo-globex", "initech": "sk-demo-initech"}
POLICY_CODES = {"rate_limit_requests", "rate_limit_tokens", "budget_exceeded", "route_not_allowed", "input_too_long"}

THRESHOLDS: dict[str, tuple[str, float]] = {
    # metric: (direction, value)
    "availability": (">=", 0.995),
    "cost_savings": (">=", 0.50),
    "routing_accuracy": (">=", 0.85),
    "p95_latency_s": ("<=", 4.0),
    "wrong_cache_hits": ("<=", 0),
    "cross_tenant_cache_hits": ("<=", 0),
    "pii_leaks": ("<=", 0),
    "budget_overruns": ("<=", 0),
}


@dataclass
class Item:
    t: float
    tenant: str
    intent: Intent
    text: str
    route: str
    temperature: float


@dataclass
class Scenario:
    requests: int = 600
    seed: int = 7
    interval_s: float = 0.5
    outage: tuple[float, float] = (100.0, 160.0)  # seconds after start; primary provider down
    alpha_429: float = 0.04
    beta_429: float = 0.02
    long_tail: float = 0.45  # share of one-off questions


def make_workload(scenario: Scenario, start: float) -> list[Item]:
    rng = random.Random(scenario.seed)
    # Popularity follows a Zipf-like curve: a few questions are asked a lot, most rarely.
    order = list(INTENTS)
    rng.shuffle(order)
    weights = [1 / (rank + 1) ** 0.9 for rank in range(len(order))]
    items = []
    for n in range(scenario.requests):
        tenant = rng.choices(["acme", "globex", "initech"], weights=[0.75, 0.15, 0.10])[0]
        intent = long_tail(rng, n) if rng.random() < scenario.long_tail else rng.choices(order, weights=weights)[0]
        route = rng.choices(["auto", "fast", "smart"], weights=[0.85, 0.10, 0.05])[0]
        if tenant == "initech" and route == "smart":
            route = "auto"
        if route == "fast" and intent.label == "complex":
            route = "auto"  # nobody asks the cheap route to design a system
        temperature = 0.7 if rng.random() < 0.1 else 0.0
        items.append(
            Item(start + n * scenario.interval_s, tenant, intent, rng.choice(intent.variants), route, temperature)
        )
    return items


@dataclass
class RunResult:
    name: str
    metrics: dict[str, Any]
    policy: dict[str, int] = field(default_factory=dict)
    failures: dict[str, int] = field(default_factory=dict)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def run_once(config: GatewayConfig, scenario: Scenario, features: Features, name: str) -> RunResult:
    clock = VirtualClock()
    start = clock.time()
    providers = {
        "alpha": MockProvider(
            "alpha",
            clock,
            seed=scenario.seed,
            rate_limit_prob=scenario.alpha_429,
            outages=[Outage(start + scenario.outage[0], start + scenario.outage[1])],
        ),
        "beta": MockProvider("beta", clock, seed=scenario.seed + 1, rate_limit_prob=scenario.beta_429),
    }
    gateway = Gateway(config, clock=clock, providers=providers, features=features, seed=scenario.seed)
    workload = make_workload(scenario, start)

    intent_of: dict[str, str] = {}
    latencies: list[float] = []
    policy: dict[str, int] = {}
    failures: dict[str, int] = {}
    served = routed_ok = routed_total = fallbacks = 0
    cache_exact = cache_norm = wrong_hits = cross_tenant = 0
    actual_cost = baseline_cost = 0.0
    strong = config.models[config.routes[config.auto.complex][0]] if config.auto else None

    for i, item in enumerate(workload):
        clock.set(item.t)  # each request starts at its own arrival time, as if concurrent
        request = ChatRequest(
            model=item.route,
            messages=[ChatMessage(role="user", content=item.text)],
            temperature=item.temperature,
        )
        request_id = f"r{i:04d}"
        intent_of[request_id] = item.intent.id
        try:
            result = gateway.handle(TENANT_KEYS[item.tenant], request, request_id=request_id)
        except GatewayError as error:
            bucket = policy if error.code in POLICY_CODES else failures
            bucket[error.code] = bucket.get(error.code, 0) + 1
            continue
        served += 1
        latencies.append(result.latency_s)
        actual_cost += result.cost_usd
        if result.cache == "exact":
            cache_exact += 1
        elif result.cache == "normalized":
            cache_norm += 1
        if result.cache_source:
            if intent_of.get(result.cache_source["request_id"]) != item.intent.id:
                wrong_hits += 1
            if result.cache_source["tenant"] != item.tenant:
                cross_tenant += 1
        if result.attempts and result.attempts[-1].model != config.routes[result.route][0]:
            fallbacks += 1
        if item.route == "auto" and result.complexity:
            routed_total += 1
            routed_ok += result.complexity.label == item.intent.label
        if strong:
            # What the same request costs with no gateway: always the strongest model, never cached.
            cleaned = [ChatMessage(role="user", content=redact(item.text)[0])]
            out = providers[strong.provider].expected_output_tokens(strong, cleaned, config.default_max_tokens)
            baseline_cost += strong.cost(estimate_messages(cleaned), out)

    planted = [p for intent in INTENTS for p in intent.pii]
    leaks = sum(1 for p in providers.values() for prompt in p.received for s in planted if s in prompt)
    overruns = sum(
        1 for t in config.tenants.values() if gateway.budgets.spent_this_period(t.name) > t.monthly_budget_usd + 1e-12
    )
    admitted = len(workload) - sum(policy.values())
    upstream_calls = sum(p.calls for p in providers.values())
    metrics = {
        "requests": len(workload),
        "admitted": admitted,
        "served": served,
        "availability": served / admitted if admitted else 0.0,
        "p50_latency_s": _percentile(latencies, 0.50),
        "p95_latency_s": _percentile(latencies, 0.95),
        "p99_latency_s": _percentile(latencies, 0.99),
        "mean_latency_s": statistics.fmean(latencies) if latencies else 0.0,
        "cache_hit_rate": (cache_exact + cache_norm) / served if served else 0.0,
        "cache_exact_hits": cache_exact,
        "cache_normalized_hits": cache_norm,
        "wrong_cache_hits": wrong_hits,
        "cross_tenant_cache_hits": cross_tenant,
        "routing_accuracy": routed_ok / routed_total if routed_total else 0.0,
        "routed_requests": routed_total,
        "fallbacks": fallbacks,
        "circuit_openings": sum(b.times_opened for b in gateway.router.breakers.values()),
        "upstream_calls": upstream_calls,
        "cost_usd": actual_cost,
        "baseline_cost_usd": baseline_cost,
        "cost_savings": 1 - actual_cost / baseline_cost if baseline_cost else 0.0,
        "pii_leaks": leaks,
        "budget_overruns": overruns,
        "spend_by_tenant": {t: round(gateway.budgets.spent_this_period(t), 6) for t in config.tenants},
    }
    return RunResult(name, metrics, policy, failures)


ABLATIONS = {
    "full": Features(),
    "no cache": Features(cache=False),
    "no routing (always smart)": Features(routing=False),
    "no fallback": Features(fallback=False),
    "none (single model, no cache)": Features(cache=False, routing=False, fallback=False),
}


def check(metrics: dict[str, Any]) -> list[str]:
    failed = []
    for name, (op, bound) in THRESHOLDS.items():
        value = metrics[name]
        ok = value >= bound if op == ">=" else value <= bound
        if not ok:
            failed.append(f"{name} = {value:.4g} (needs {op} {bound:g})")
    return failed


def run_bench(scenario: Scenario | None = None, config: GatewayConfig | None = None) -> dict[str, Any]:
    scenario = scenario or Scenario()
    config = config or load_config(env={})
    runs = [run_once(config, scenario, features, name) for name, features in ABLATIONS.items()]
    full = runs[0]
    return {
        "scenario": scenario.__dict__,
        "thresholds": {k: {"op": op, "value": v} for k, (op, v) in THRESHOLDS.items()},
        "runs": [{"name": r.name, "metrics": r.metrics, "policy": r.policy, "failures": r.failures} for r in runs],
        "failed_checks": check(full.metrics),
    }


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def render_markdown(report: dict[str, Any]) -> str:
    sc = report["scenario"]
    full = report["runs"][0]
    m = full["metrics"]
    lines = [
        "# Switchyard benchmark report",
        "",
        f"{m['requests']} requests from 3 tenants, one every {sc['interval_s']}s of simulated time (seed "
        f"{sc['seed']}). The primary provider is down from t={sc['outage'][0]:g}s to t={sc['outage'][1]:g}s, "
        f"and returns random 429s on {_pct(sc['alpha_429'])} of calls ({_pct(sc['beta_429'])} for the backup). "
        f"{_pct(sc['long_tail'])} of questions are one-offs; the rest repeat with paraphrases and near-misses.",
        "",
        "## Gate (full configuration)",
        "",
        "| Check | Result | Threshold | Pass |",
        "|---|---|---|---|",
    ]
    for name, t in report["thresholds"].items():
        value = m[name]
        shown = _pct(value) if name in ("availability", "cost_savings", "routing_accuracy") else f"{value:g}"
        bound = _pct(t["value"]) if name in ("availability", "cost_savings", "routing_accuracy") else f"{t['value']:g}"
        ok = value >= t["value"] if t["op"] == ">=" else value <= t["value"]
        lines.append(f"| {name} | {shown} | {t['op']} {bound} | {'yes' if ok else 'NO'} |")
    lines += [
        "",
        "## Traffic",
        "",
        f"- Admitted: {m['admitted']} of {m['requests']}. Turned away by policy: "
        + (", ".join(f"{k} {v}" for k, v in sorted(full["policy"].items())) or "none")
        + ".",
        f"- Served: {m['served']}. Upstream failures: "
        + (", ".join(f"{k} {v}" for k, v in sorted(full["failures"].items())) or "none")
        + ".",
        f"- Cache: {m['cache_exact_hits']} exact and {m['cache_normalized_hits']} normalized hits "
        f"({_pct(m['cache_hit_rate'])} of served), {m['wrong_cache_hits']} wrong, "
        f"{m['cross_tenant_cache_hits']} across tenants.",
        f"- Routing: {m['routed_requests']} auto-routed requests, "
        f"{_pct(m['routing_accuracy'])} matched the hand label.",
        f"- Resilience: {m['fallbacks']} requests served by a fallback model, circuit opened "
        f"{m['circuit_openings']} times, {m['upstream_calls']} upstream calls in total.",
        f"- Spend: ${m['cost_usd']:.4f} vs ${m['baseline_cost_usd']:.4f} for the same traffic on the strongest "
        f"model with no cache ({_pct(m['cost_savings'])} saved). By tenant: "
        + ", ".join(f"{k} ${v:.4f}" for k, v in m["spend_by_tenant"].items())
        + ".",
        "",
        "## Ablation: what each feature buys",
        "",
        "| Configuration | Served | Availability | p95 latency | Cache hits | Cost per 1k served | Saved vs baseline |",
        "|---|---|---|---|---|---|---|",
    ]
    for run in report["runs"]:
        r = run["metrics"]
        lines.append(
            f"| {run['name']} | {r['served']} | {_pct(r['availability'])} | {r['p95_latency_s']:.2f}s "
            f"| {_pct(r['cache_hit_rate'])} | ${1000 * r['cost_usd'] / max(1, r['served']):.3f} "
            f"| {_pct(r['cost_savings'])} |"
        )
    lines += [
        "",
        "Availability counts requests that passed policy (rate limits, budgets). Turning routing off sends "
        "everything to the strong model, so tenants hit their budgets sooner and fewer requests are served.",
    ]
    lines += [
        "",
        "Result: "
        + ("all checks passed." if not report["failed_checks"] else "FAILED: " + "; ".join(report["failed_checks"])),
    ]
    return "\n".join(lines) + "\n"


def write_report(report: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md = out / "benchmark.md"
    js = out / "benchmark.json"
    md.write_text(render_markdown(report))
    js.write_text(json.dumps(report, indent=2))
    return md, js
