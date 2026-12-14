from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from switchyard.api import create_app

from .conftest import ACME, INITECH

AUTH = {"authorization": f"Bearer {ACME}"}


@pytest.fixture
def client(gateway):
    return TestClient(create_app(gateway))


def chat(client, content="What is JSON?", headers=AUTH, **extra):
    body = {"model": "auto", "messages": [{"role": "user", "content": content}], **extra}
    return client.post("/v1/chat/completions", json=body, headers=headers)


def test_openai_shaped_response(client):
    response = chat(client, "What is JSON? write to a@b.co")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
    assert body["switchyard"]["route"] == "fast" and body["switchyard"]["redacted"] == {"EMAIL": 1}
    assert response.headers["x-switchyard-model"] == "alpha-small"
    assert response.headers["x-switchyard-cache"] == "miss"
    assert response.headers["x-switchyard-redacted"] == "EMAIL=1"
    assert response.headers["x-switchyard-complexity"].startswith("simple")

    cached = chat(client, "What is JSON? write to a@b.co")
    assert cached.headers["x-switchyard-cache"] == "exact"
    assert cached.json()["usage"]["total_tokens"] == 0


def test_request_id_is_echoed(client):
    response = chat(client, headers={**AUTH, "x-request-id": "abc123"})
    assert response.headers["x-request-id"] == "abc123"


def test_streaming(client):
    response = chat(client, stream=True)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text.startswith("[alpha-small]")
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize(
    "headers, status, code",
    [({}, 401, "missing_api_key"), ({"authorization": "Bearer nope"}, 401, "invalid_api_key")],
)
def test_auth_errors(client, headers, status, code):
    response = chat(client, headers=headers)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert response.json()["error"]["type"] == "authentication_error"


def test_validation_errors_are_openai_style(client):
    response = client.post("/v1/chat/completions", json={"model": "auto", "messages": []}, headers=AUTH)
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    bad_role = {"model": "auto", "messages": [{"role": "robot", "content": "hi"}]}
    assert client.post("/v1/chat/completions", json=bad_role, headers=AUTH).status_code == 400


def test_rate_limit_sets_retry_after(client):
    headers = {"authorization": f"Bearer {INITECH}"}
    codes = [chat(client, f"q{i}", headers=headers).status_code for i in range(7)]
    assert codes[:6] == [200] * 6 and codes[6] == 429
    response = chat(client, "q7", headers=headers)
    assert int(response.headers["retry-after"]) >= 1
    assert response.json()["error"]["type"] == "rate_limit_error"


def test_models_usage_health_metrics(client):
    chat(client)
    models = client.get("/v1/models", headers={"authorization": f"Bearer {INITECH}"}).json()
    assert [m["id"] for m in models["data"]] == ["auto", "fast"]
    usage = client.get("/v1/usage", headers=AUTH).json()
    assert usage["tenant"] == "acme" and usage["requests"] == 1 and usage["budget_left_usd"] < 25
    assert client.get("/v1/usage").status_code == 401
    health = client.get("/healthz").json()
    assert health["status"] == "ok" and set(health["circuits"]) == {
        "alpha-small",
        "alpha-large",
        "beta-small",
        "beta-large",
    }
    metrics = client.get("/metrics")
    assert metrics.headers["content-type"].startswith("text/plain")
    assert 'switchyard_requests_total{cache="miss",model="alpha-small",outcome="ok",route="fast",tenant="acme"} 1' in (
        metrics.text
    )
