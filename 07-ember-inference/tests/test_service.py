import json

from conftest import CHARS
from fastapi.testclient import TestClient

from ember.service import create_app


def client(target):
    return TestClient(create_app(target, num_blocks=64, block_size=4))


def test_completion_and_usage(target):
    with client(target) as c:
        r = c.post("/v1/completions", json={"prompt": "hello world", "max_tokens": 9, "temperature": 0})
        assert r.status_code == 200
        body = r.json()
        assert body["usage"] == {"prompt_tokens": 11, "completion_tokens": 9}
        assert len(body["choices"][0]["text"]) == 9 and body["choices"][0]["finish_reason"] == "length"
        assert c.get("/healthz").json()["status"] == "ok"
        assert "ember_generated_tokens_total 9" in c.get("/metrics").text


def test_streaming_matches_non_streaming(target):
    with client(target) as c:
        req = {"prompt": "the cat sat", "max_tokens": 12, "temperature": 0.7, "seed": 3}
        full = c.post("/v1/completions", json=req).json()["choices"][0]["text"]
        with c.stream("POST", "/v1/completions", json={**req, "stream": True}) as r:
            events = [line[6:] for line in r.iter_lines() if line.startswith("data: ")]
        assert events[-1] == "[DONE]"
        chunks = [json.loads(e)["choices"][0] for e in events[:-1]]
        assert "".join(ch["text"] for ch in chunks) == full
        assert chunks[-1]["finish_reason"] == "length"


def test_rejects_unknown_characters_and_long_prompts(target):
    with client(target) as c:
        assert c.post("/v1/completions", json={"prompt": "HELLO"}).status_code == 400
        assert c.post("/v1/completions", json={"prompt": CHARS[0] * 64}).status_code == 400
        assert c.post("/v1/completions", json={"prompt": "ok", "max_tokens": 0}).status_code == 422
