from __future__ import annotations

import pytest

from switchyard.router import Router, classify
from switchyard.types import ChatMessage, Completion, GatewayError, ProviderError


def m(text: str, role: str = "user") -> ChatMessage:
    return ChatMessage(role=role, content=text)


@pytest.mark.parametrize(
    "text, label",
    [
        ("What is the capital of France?", "simple"),
        ("Translate 'thanks' into German", "simple"),
        ("Analyze the trade-offs between Kafka and SQS and propose a migration plan", "complex"),
        ("Why does this fail?\n```python\nprint(x)\n```", "complex"),
        ("Optimize: SELECT * FROM t WHERE a = 1", "complex"),
        ("word " * 500, "complex"),
    ],
)
def test_classify(text, label):
    result = classify([m(text)])
    assert result.label == label
    assert result.reasons


class Scripted:
    """A provider that plays back a script of outcomes per model."""

    def __init__(self, clock, script: dict[str, list]):
        self.name = "scripted"
        self.clock = clock
        self.script = script
        self.calls: list[str] = []

    def complete(self, model, messages, temperature, max_tokens, timeout_s):
        self.calls.append(model.name)
        self.clock.sleep(0.1)
        outcome = self.script[model.name].pop(0) if self.script.get(model.name) else "ok"
        if outcome != "ok":
            raise ProviderError(outcome, f"{model.name} {outcome}")
        return Completion("answer", 10, 5, model.name)


@pytest.fixture
def make_router(config, clock):
    def _make(script, **kwargs):
        provider = Scripted(clock, script)
        router = Router(config, {"alpha": provider, "beta": provider}, clock, **kwargs)
        return router, provider

    return _make


def chain(router, route="smart"):
    return router.resolve(route, [m("hi")])[1]


def test_resolve_auto(make_router):
    router, _ = make_router({})
    route, models, complexity = router.resolve("auto", [m("What is JSON?")])
    assert route == "fast" and [x.name for x in models] == ["alpha-small", "beta-small"]
    assert complexity.label == "simple"
    route, _, _ = router.resolve("auto", [m("Design a scalable architecture and analyze trade-offs")])
    assert route == "smart"
    with pytest.raises(GatewayError) as exc:
        router.resolve("turbo", [m("hi")])
    assert exc.value.code == "unknown_route"


def test_ablation_switches(make_router):
    router, _ = make_router({}, routing=False, fallback=False)
    route, models, _ = router.resolve("auto", [m("What is JSON?")])
    assert route == "smart" and len(models) == 1


def test_retry_then_success(make_router, clock):
    router, _provider = make_router({"alpha-large": ["rate_limited"]})
    _completion, model, attempts = router.complete(chain(router), [m("hi")], 0, 100, clock.time() + 30)
    assert model.name == "alpha-large"
    assert [a.outcome for a in attempts] == ["rate_limited", "ok"]


def test_fallback_after_retries(make_router, clock):
    router, _provider = make_router({"alpha-large": ["server", "server"]})
    _, model, attempts = router.complete(chain(router), [m("hi")], 0, 100, clock.time() + 30)
    assert model.name == "beta-large"
    assert [a.outcome for a in attempts] == ["server", "server", "ok"]


def test_auth_error_falls_back_without_retry(make_router, clock):
    router, provider = make_router({"alpha-large": ["auth"]})
    _, model, _ = router.complete(chain(router), [m("hi")], 0, 100, clock.time() + 30)
    assert model.name == "beta-large" and provider.calls == ["alpha-large", "beta-large"]


def test_bad_request_stops_immediately(make_router, clock):
    router, provider = make_router({"alpha-large": ["bad_request"]})
    with pytest.raises(GatewayError) as exc:
        router.complete(chain(router), [m("hi")], 0, 100, clock.time() + 30)
    assert exc.value.status == 400 and provider.calls == ["alpha-large"]


def test_all_fail_gives_502_with_attempts(make_router, clock):
    router, _ = make_router({"alpha-large": ["server"] * 2, "beta-large": ["server"] * 2})
    with pytest.raises(GatewayError) as exc:
        router.complete(chain(router), [m("hi")], 0, 100, clock.time() + 30)
    assert exc.value.status == 502 and len(exc.value.attempts) == 4


def test_open_circuit_is_skipped(make_router, clock):
    router, provider = make_router({"alpha-large": ["server"] * 3})
    for _ in range(2):
        router.complete(chain(router), [m("hi")], 0, 100, clock.time() + 30)
    assert router.breakers["alpha-large"].state == "open"
    provider.calls.clear()
    _, _model, attempts = router.complete(chain(router), [m("hi")], 0, 100, clock.time() + 30)
    assert provider.calls == ["beta-large"] and attempts[0].outcome == "circuit_open"


def test_deadline(make_router, clock):
    router, _ = make_router({"alpha-large": ["timeout"] * 5})
    with pytest.raises(GatewayError) as exc:
        router.complete(chain(router), [m("hi")], 0, 100, clock.time() + 0.05)
    assert exc.value.status == 504
