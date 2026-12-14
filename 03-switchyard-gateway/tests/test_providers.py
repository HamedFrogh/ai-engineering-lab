from __future__ import annotations

import json

import httpx
import pytest

from switchyard.config import ModelConfig, ProviderConfig
from switchyard.providers import (
    GeminiProvider,
    MockProvider,
    OpenAICompatibleProvider,
    Outage,
    build_provider,
    classify_status,
)
from switchyard.types import ChatMessage, ProviderError

MODEL = ModelConfig("flash", "gemini", "gemini-3.8-flash", 0.1, 0.4)
MESSAGES = [ChatMessage(role="system", content="Be brief."), ChatMessage(role="user", content="Hi")]


def transport(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize(
    "status, kind",
    [
        (429, "rate_limited"),
        (401, "auth"),
        (403, "auth"),
        (404, "not_found"),
        (408, "timeout"),
        (500, "server"),
        (503, "server"),
        (400, "bad_request"),
        (422, "bad_request"),
    ],
)
def test_classify_status(status, kind):
    assert classify_status(status) == kind


def test_gemini_request_and_response_mapping():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["key"] = request.headers["x-goog-api-key"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Hello"}, {"text": "!"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 3, "thoughtsTokenCount": 4},
            },
        )

    provider = GeminiProvider("gemini", "test-key", client=transport(handler))
    result = provider.complete(MODEL, MESSAGES, temperature=0.2, max_tokens=50, timeout_s=5)
    assert seen["url"].endswith("/models/gemini-3.8-flash:generateContent")
    assert seen["key"] == "test-key"
    assert seen["body"]["systemInstruction"] == {"parts": [{"text": "Be brief."}]}
    assert seen["body"]["contents"] == [{"role": "user", "parts": [{"text": "Hi"}]}]
    assert seen["body"]["generationConfig"] == {"maxOutputTokens": 50, "temperature": 0.2}
    assert (result.text, result.input_tokens, result.output_tokens) == ("Hello!", 12, 7)


def test_gemini_errors_are_classified():
    def handler(request):
        return httpx.Response(429, json={"error": {"message": "quota"}}, headers={"retry-after": "3"})

    with pytest.raises(ProviderError) as exc:
        GeminiProvider("gemini", "k", client=transport(handler)).complete(MODEL, MESSAGES, None, 10, 5)
    assert exc.value.kind == "rate_limited" and exc.value.retry_after == 3.0 and "quota" in exc.value.message


def test_gemini_blocked_prompt_and_missing_key():
    def handler(request):
        return httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})

    with pytest.raises(ProviderError) as exc:
        GeminiProvider("gemini", "k", client=transport(handler)).complete(MODEL, MESSAGES, None, 10, 5)
    assert exc.value.kind == "bad_request" and "SAFETY" in exc.value.message
    with pytest.raises(ProviderError) as exc:
        GeminiProvider("gemini", "").complete(MODEL, MESSAGES, None, 10, 5)
    assert exc.value.kind == "auth"


def test_network_timeout_becomes_timeout_error():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ProviderError) as exc:
        OpenAICompatibleProvider("local", "http://x/v1", client=transport(handler)).complete(MODEL, MESSAGES, 0, 5, 1)
    assert exc.value.kind == "timeout"


def test_openai_compatible_mapping():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "Hey"}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 2},
            },
        )

    provider = OpenAICompatibleProvider("local", "http://x/v1/", api_key="abc", client=transport(handler))
    result = provider.complete(MODEL, MESSAGES, None, 5, 5)
    assert seen["auth"] == "Bearer abc"
    assert seen["body"]["model"] == "gemini-3.8-flash" and "temperature" not in seen["body"]
    assert result.finish_reason == "length" and result.output_tokens == 2


def test_mock_is_deterministic_and_injects_faults(clock):
    model = ModelConfig("m", "p", "m", 1, 1, options={"mock_output_tokens": 50, "mock_latency_s": 0.5})
    a = MockProvider("p", clock).complete(model, MESSAGES, None, 100, 10)
    b = MockProvider("p", clock).complete(model, MESSAGES, None, 100, 10)
    assert a == b and a.output_tokens >= 50
    start = clock.time()
    down = MockProvider("p", clock, outages=[Outage(start, start + 5)])
    with pytest.raises(ProviderError) as exc:
        down.complete(model, MESSAGES, None, 100, 10)
    assert exc.value.kind == "server"
    with pytest.raises(ProviderError) as exc:
        MockProvider("p", clock, rate_limit_prob=1.0).complete(model, MESSAGES, None, 100, 10)
    assert exc.value.kind == "rate_limited"
    with pytest.raises(ProviderError) as exc:
        MockProvider("p", clock).complete(model, MESSAGES, None, 100, timeout_s=0.1)
    assert exc.value.kind == "timeout"
    assert down.received == ["Be brief.\nHi"]


def test_build_provider(clock):
    assert isinstance(build_provider(ProviderConfig("m", "mock"), clock), MockProvider)
    gemini = build_provider(ProviderConfig("g", "gemini", {"api_key_env": "K"}), clock, env={"K": "v"})
    assert isinstance(gemini, GeminiProvider) and gemini.api_key == "v"
    with pytest.raises(ValueError):
        build_provider(ProviderConfig("o", "openai"), clock)
