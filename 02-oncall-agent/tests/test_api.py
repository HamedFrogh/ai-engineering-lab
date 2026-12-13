from fastapi.testclient import TestClient

from oncall_agent.api import create_app
from oncall_agent.config import Settings


def client(tmp_path, token=""):
    settings = Settings(gemini_api_key="", gemini_models=("m",), home=tmp_path / "home", approver_token=token)
    return TestClient(create_app(settings, offline=True))


def test_health_and_scenarios(tmp_path):
    c = client(tmp_path)
    assert c.get("/health").json()["model"] == "offline-planner"
    assert any(s["id"] == "memory-leak-search" for s in c.get("/scenarios").json())


def test_run_waits_for_approval_then_completes(tmp_path):
    c = client(tmp_path)
    run = c.post("/runs", json={"scenario_id": "memory-leak-search"})
    assert run.status_code == 201
    body = run.json()
    assert body["status"] == "waiting_approval" and body["pending_approval"]["tool"] == "restart_service"

    done = c.post(f"/runs/{body['id']}/approval", json={"approve": True, "note": "ok"}).json()
    assert done["status"] == "completed" and done["report"]["root_cause"] == "memory_leak"
    assert c.post(f"/runs/{body['id']}/approval", json={"approve": True}).status_code == 409
    assert "restart_service" in c.get(f"/runs/{body['id']}/timeline").text
    assert c.get(f"/runs/{body['id']}").json()["events"]
    assert c.get("/runs").json()[0]["id"] == body["id"]


def test_approval_token(tmp_path):
    c = client(tmp_path, token="s3cret")
    run_id = c.post("/runs", json={"scenario_id": "bad-deploy-checkout"}).json()["id"]
    assert c.post(f"/runs/{run_id}/approval", json={"approve": True}).status_code == 401
    ok = c.post(
        f"/runs/{run_id}/approval", json={"approve": False, "note": "not now"}, headers={"x-approver-token": "s3cret"}
    )
    assert ok.status_code == 200 and ok.json()["report"]["escalate"] is True


def test_errors(tmp_path):
    c = client(tmp_path)
    assert c.post("/runs", json={"scenario_id": "nope"}).status_code == 404
    assert c.get("/runs/abcdefabcdef").status_code == 404
    assert c.get("/runs/not-an-id").status_code == 404
    assert c.post("/runs", json={}).status_code == 422
