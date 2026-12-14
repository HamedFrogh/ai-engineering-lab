from __future__ import annotations

import pytest

from switchyard.cache import ResponseCache, signature
from switchyard.types import ChatMessage, Completion

PARAMS = {"route": "fast", "temperature": 0.0, "max_tokens": 512}


def msgs(*texts: str) -> list[ChatMessage]:
    roles = ["user", "assistant"]
    return [ChatMessage(role=roles[i % 2], content=t) for i, t in enumerate(texts)]


def answer(text: str = "Paris") -> Completion:
    return Completion(text=text, input_tokens=10, output_tokens=5, model="alpha-small")


@pytest.mark.parametrize(
    "a, b",
    [
        ("What is the capital of France?", "whats the capital of france"),
        ("What is the capital of France?", "Can you tell me the capital of France please?"),
        ("Convert 5 km to miles", "convert 5 KM to miles."),
        ("How do I undo the last git commit?", "how do i undo the last git commit"),
        ("What is JSON?", "Quick question: what's JSON?"),
        ("What is 1,000 + 2?", "what is 1000 + 2"),
    ],
)
def test_paraphrases_share_a_signature(a, b):
    assert signature(a) == signature(b)


@pytest.mark.parametrize(
    "a, b",
    [
        ("What is the capital of France?", "What is the capital of Spain?"),
        ("Convert 5 km to miles", "Convert 50 km to miles"),
        ("Convert 5 km to miles", "Convert 5 miles to km"),
        ("Is Python faster than Java?", "Is Java faster than Python?"),
        ("Is it safe to delete node_modules?", "Is it not safe to delete node_modules?"),
        ("Why is the build slow?", "How is the build slow?"),
        ("How many days are in February 2028?", "How many days are in February 2027?"),
    ],
)
def test_near_misses_never_share_a_signature(a, b):
    assert signature(a) != signature(b)


def test_exact_then_normalized_hits(clock):
    cache = ResponseCache(clock)
    cache.put("acme", msgs("What is the capital of France?"), PARAMS, answer())
    assert cache.get("acme", msgs("What is the capital of France?"), PARAMS)[1] == "exact"
    assert cache.get("acme", msgs("whats the capital of france"), PARAMS)[1] == "normalized"
    assert cache.get("acme", msgs("What is the capital of Spain?"), PARAMS)[1] == "miss"


def test_tenants_and_routes_are_isolated(clock):
    cache = ResponseCache(clock)
    cache.put("acme", msgs("What is JSON?"), PARAMS, answer())
    assert cache.get("globex", msgs("What is JSON?"), PARAMS)[1] == "miss"
    assert cache.get("acme", msgs("What is JSON?"), {**PARAMS, "route": "smart"})[1] == "miss"
    assert cache.get("acme", msgs("What is JSON?"), {**PARAMS, "max_tokens": 64})[1] == "miss"


def test_earlier_turns_must_match_exactly(clock):
    cache = ResponseCache(clock)
    cache.put("acme", msgs("I use Postgres.", "Noted.", "What is the max connections default?"), PARAMS, answer())
    hit = cache.get("acme", msgs("I use Postgres.", "Noted.", "what's the max connections default"), PARAMS)
    assert hit[1] == "normalized"
    other = cache.get("acme", msgs("I use MySQL.", "Noted.", "what's the max connections default"), PARAMS)
    assert other[1] == "miss"


def test_ttl_and_lru(clock):
    cache = ResponseCache(clock, ttl_s=60, max_entries=2)
    cache.put("t", msgs("one"), PARAMS, answer())
    clock.sleep(61)
    assert cache.get("t", msgs("one"), PARAMS)[1] == "miss"
    for q in ("a1", "b2", "c3"):
        cache.put("t", msgs(q), PARAMS, answer())
    assert cache.get("t", msgs("a1"), PARAMS)[1] == "miss"  # evicted
    assert cache.get("t", msgs("c3"), PARAMS)[1] == "exact"
    assert len(cache) == 2


def test_answer_from_the_future_is_ignored(clock):
    cache = ResponseCache(clock)
    clock.sleep(10)
    cache.put("t", msgs("q"), PARAMS, answer())
    clock.set(clock.time() - 5)
    assert cache.get("t", msgs("q"), PARAMS)[1] == "miss"


def test_normalized_layer_can_be_disabled(clock):
    cache = ResponseCache(clock, normalized=False)
    cache.put("t", msgs("What is JSON?"), PARAMS, answer())
    assert cache.get("t", msgs("what's JSON"), PARAMS)[1] == "miss"
