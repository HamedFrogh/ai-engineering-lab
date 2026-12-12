import json

import httpx
import pytest

from groundwork.llm import GeminiClient, GeminiEmbedder, LLMAuthError, LLMError


def ok_body(text="Hello [1]", prompt=12, out=3):
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}}],
        "usageMetadata": {"promptTokenCount": prompt, "candidatesTokenCount": out},
    }


def make_client(handler, models=("model-a", "model-b"), retries=1):
    return GeminiClient(
        "test-key",
        list(models),
        max_retries=retries,
        transport=httpx.MockTransport(handler),
        sleep=lambda s: None,
    )


def test_success_parses_text_usage_and_sends_key_in_header():
    seen = {}

    def handler(request: httpx.Request):
        seen["key"] = request.headers["x-goog-api-key"]
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=ok_body())

    response = make_client(handler).generate("question", system="rules")
    assert response.text == "Hello [1]" and response.model == "model-a"
    assert (response.prompt_tokens, response.output_tokens) == (12, 3)
    assert seen["key"] == "test-key" and "key=" not in seen["url"]  # key never in the URL
    assert seen["body"]["systemInstruction"]["parts"][0]["text"] == "rules"
    assert not response.fell_back


def test_rate_limit_is_retried_then_succeeds():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": {"message": "slow down"}})
        return httpx.Response(200, json=ok_body())

    response = make_client(handler).generate("q")
    assert len(calls) == 2 and response.model == "model-a"


def test_falls_back_to_next_model_when_first_is_unavailable():
    def handler(request):
        if "model-a" in request.url.path:
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        return httpx.Response(200, json=ok_body("from b"))

    response = make_client(handler).generate("q")
    assert response.model == "model-b" and response.text == "from b" and response.fell_back


def test_unknown_model_moves_on_without_retrying():
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if "model-a" in request.url.path:
            return httpx.Response(404, json={"error": {"message": "not found"}})
        return httpx.Response(200, json=ok_body())

    make_client(handler, retries=3).generate("q")
    assert sum("model-a" in c for c in calls) == 1


def test_bad_api_key_raises_immediately_without_fallback():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(
            400, json={"error": {"message": "API key not valid. Please pass a valid API key."}}
        )

    with pytest.raises(LLMAuthError):
        make_client(handler).generate("q")
    assert len(calls) == 1


def test_all_models_failing_raises():
    with pytest.raises(LLMError):
        make_client(lambda r: httpx.Response(500, json={})).generate("q")


def test_blocked_prompt_raises():
    body = {"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}}
    with pytest.raises(LLMError, match="SAFETY"):
        make_client(lambda r: httpx.Response(200, json=body)).generate("q")


def test_generate_json_accepts_fenced_json():
    client = make_client(lambda r: httpx.Response(200, json=ok_body('```json\n{"claims": 2}\n```')))
    data, _ = client.generate_json("q")
    assert data == {"claims": 2}


def test_embedder_batches_requests():
    sizes = []

    def handler(request):
        reqs = json.loads(request.content)["requests"]
        sizes.append(len(reqs))
        return httpx.Response(200, json={"embeddings": [{"values": [0.1, 0.2]} for _ in reqs]})

    embedder = GeminiEmbedder("k", "embed-model", batch_size=2, transport=httpx.MockTransport(handler))
    vectors = embedder.embed(["a", "b", "c"])
    assert sizes == [2, 1] and len(vectors) == 3
