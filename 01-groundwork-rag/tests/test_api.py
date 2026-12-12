from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from groundwork.api import create_app
from groundwork.llm import LLMError
from groundwork.rag import RagPipeline


@pytest.fixture
def client(settings, pipeline):
    return TestClient(create_app(settings, pipeline))


def test_health(client):
    data = client.get("/health").json()
    assert data["status"] == "ok" and data["documents"] == 7 and data["answer_mode"] == "offline-extractive"


def test_ask_returns_cited_answer(client):
    response = client.post("/ask", json={"question": "How often are service credentials rotated?"})
    assert response.status_code == 200
    data = response.json()
    assert "90 days" in data["answer"] and data["grounded"] and data["citations"]
    assert data["sources"]


def test_ask_can_omit_sources(client):
    data = client.post(
        "/ask", json={"question": "How often are service credentials rotated?", "include_sources": False}
    ).json()
    assert "sources" not in data


def test_ask_refuses_off_topic(client):
    data = client.post("/ask", json={"question": "What is the capital of Australia?"}).json()
    assert data["refused"] is True


@pytest.mark.parametrize(
    "body", [{}, {"question": ""}, {"question": "x" * 2001}, {"question": "ok", "top_k": 0}]
)
def test_ask_validates_input(client, body):
    assert client.post("/ask", json=body).status_code == 422


def test_search_and_documents(client):
    hits = client.get("/search", params={"q": "deploy rollback", "k": 2}).json()["hits"]
    assert len(hits) == 2 and hits[0]["doc_id"] == "deployment-guide.md"
    assert "api-rate-limits.html" in client.get("/documents").json()["documents"]


def test_stats_reflect_requests(client):
    client.post("/ask", json={"question": "How often are service credentials rotated?"})
    assert client.get("/stats").json()["requests"] >= 1


def test_model_outage_returns_503(settings, sample_index):
    class Down:
        model = "down"

        def generate(self, question, hits):
            raise LLMError("unavailable")

    client = TestClient(create_app(settings, RagPipeline(sample_index, Down())))
    response = client.post("/ask", json={"question": "How often are service credentials rotated?"})
    assert response.status_code == 503 and "unavailable" in response.json()["detail"]


def test_reindex_is_disabled_without_token(client):
    assert client.post("/reindex").status_code == 403


def test_reindex_requires_the_right_token(settings, pipeline):
    client = TestClient(create_app(replace(settings, admin_token="s3cret"), pipeline))
    assert client.post("/reindex", headers={"x-admin-token": "wrong"}).status_code == 401
    ok = client.post("/reindex", headers={"x-admin-token": "s3cret"})
    assert ok.status_code == 200 and ok.json()["documents"] == 7
