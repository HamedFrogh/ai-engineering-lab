from __future__ import annotations

import json

import pytest

from switchyard.gateway import Features, Gateway
from switchyard.types import ChatMessage, ChatRequest, GatewayError

from .conftest import ACME, GLOBEX, INITECH, ask


def test_auth(gateway):
    with pytest.raises(GatewayError) as exc:
        gateway.handle(None, ask("hi"))
    assert exc.value.status == 401 and exc.value.code == "missing_api_key"
    with pytest.raises(GatewayError) as exc:
        gateway.handle("sk-wrong", ask("hi"))
    assert exc.value.code == "invalid_api_key"


def test_route_policy(gateway):
    with pytest.raises(GatewayError) as exc:
        gateway.handle(INITECH, ask("hi", route="smart"))
    assert exc.value.status == 403


def test_happy_path_and_cache(gateway):
    first = gateway.handle(ACME, ask("What is the capital of France?"))
    assert (first.route, first.model, first.cache) == ("fast", "alpha-small", "miss")
    assert first.cost_usd > 0 and first.latency_s > 0
    second = gateway.handle(ACME, ask("whats the capital of france"))
    assert second.cache == "normalized" and second.cost_usd == 0
    assert second.cache_source["request_id"] == first.request_id
    summary = gateway.tenant_summary(gateway.config.tenants["acme"])
    assert summary["cache_hits"] == 1 and summary["saved_by_cache_usd"] > 0
    assert summary["spent_usd"] == pytest.approx(first.cost_usd, abs=1e-6)


def test_no_cache_for_random_sampling_or_other_tenants(gateway):
    gateway.handle(ACME, ask("What is JSON?"))
    assert gateway.handle(ACME, ask("What is JSON?", temperature=0.9)).cache == "off"
    assert gateway.handle(GLOBEX, ask("What is JSON?")).cache == "miss"


def test_pii_never_reaches_the_provider_or_the_ledger(config, clock, providers, tmp_path):
    ledger = tmp_path / "usage.jsonl"
    gateway = Gateway(config, clock=clock, providers=providers, ledger_path=ledger)
    result = gateway.handle(ACME, ask("Email jane@example.com and charge card 4111 1111 1111 1111"))
    assert result.redactions == {"EMAIL": 1, "CARD": 1}
    sent = providers["alpha"].received[-1]
    assert "jane@example.com" not in sent and "4111" not in sent and "[EMAIL]" in sent
    assert "jane@example.com" not in ledger.read_text()
    row = json.loads(ledger.read_text().splitlines()[-1])
    assert row["redactions"] == {"EMAIL": 1, "CARD": 1} and row["status"] == 200


def test_rate_limit(gateway):
    for i in range(6):
        gateway.handle(INITECH, ask(f"question {i}"))
    with pytest.raises(GatewayError) as exc:
        gateway.handle(INITECH, ask("one more"))
    assert exc.value.status == 429 and exc.value.retry_after > 0
    assert gateway.usage["initech"].errors["rate_limit_requests"] == 1


def test_budget_is_never_overspent(gateway):
    hard = "Design a distributed system and analyze the trade-offs, step by step. Case {}"
    with pytest.raises(GatewayError) as exc:
        for i in range(100):
            gateway.handle(GLOBEX, ask(hard.format(i)))
    assert exc.value.status == 402
    assert gateway.budgets.spent_this_period("globex") <= gateway.config.tenants["globex"].monthly_budget_usd


def test_input_too_long(gateway):
    with pytest.raises(GatewayError) as exc:
        gateway.handle(ACME, ask("x" * 70_000))
    assert exc.value.code == "input_too_long"


def test_outage_falls_back_and_upstream_failure_releases_budget(config, clock, providers):
    from switchyard.providers import Outage

    now = clock.time()
    providers["alpha"].outages.append(Outage(now, now + 1000))
    gateway = Gateway(config, clock=clock, providers=providers)
    result = gateway.handle(ACME, ask("What is YAML?"))
    assert result.model == "beta-small"
    assert [a.outcome for a in result.attempts] == ["server", "server", "ok"]

    providers["beta"].outages.append(Outage(now, now + 1000))
    with pytest.raises(GatewayError) as exc:
        gateway.handle(ACME, ask("What is TOML?"))
    assert exc.value.status == 502
    assert gateway.budgets.reserved[("acme", gateway.budgets.period())] == pytest.approx(0.0)
    assert gateway.health()["status"] == "degraded"


def test_features_off(config, clock, providers):
    gateway = Gateway(config, clock=clock, providers=providers, features=Features(cache=False, redaction=False))
    gateway.handle(ACME, ask("What is JSON? me@x.io"))
    again = gateway.handle(ACME, ask("What is JSON? me@x.io"))
    assert again.cache == "off" and "me@x.io" in providers["alpha"].received[-1]


def test_multi_turn_and_system_messages(gateway):
    request = ChatRequest(
        model="fast",
        messages=[
            ChatMessage(role="system", content="You are terse."),
            ChatMessage(role="user", content="Hi"),
            ChatMessage(role="assistant", content="Hello."),
            ChatMessage(role="user", content=[{"type": "text", "text": "What is JSON?"}]),
        ],
    )
    result = gateway.handle(ACME, request)
    assert result.route == "fast" and result.complexity is None


def test_metrics_are_recorded(gateway):
    gateway.handle(ACME, ask("What is JSON?"))
    gateway.handle(ACME, ask("What is JSON?"))
    m = gateway.metrics
    assert m.total("switchyard_requests_total", tenant="acme", outcome="ok") == 2
    assert m.total("switchyard_requests_total", cache="exact") == 1
    text = m.render()
    assert "# TYPE switchyard_request_latency_seconds histogram" in text
    assert 'switchyard_request_latency_seconds_count{route="fast"} 2' in text
