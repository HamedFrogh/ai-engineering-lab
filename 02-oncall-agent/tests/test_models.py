import json

import httpx
import pytest

from oncall_agent.agent import Agent, ApprovalDecision
from oncall_agent.environment import Environment, load_scenario
from oncall_agent.models import GeminiModel, ModelError, diagnose, to_gemini_contents
from oncall_agent.tools import TOOLS


def evidence(scenario_id):
    scenario = load_scenario(scenario_id)
    env = Environment(scenario)
    service = scenario["alert"]["service"]
    metrics = TOOLS["get_metrics"].handler(env, TOOLS["get_metrics"].parse({"service": service}))
    return metrics, env.logs(service, "WARN", None, 50), env.deploy_history(service)


@pytest.mark.parametrize(
    ("scenario_id", "cause"),
    [
        ("bad-deploy-checkout", "bad_deploy"),
        ("memory-leak-search", "memory_leak"),
        ("traffic-spike-gateway", "traffic_spike"),
        ("upstream-outage-payments", "upstream_outage"),
        ("false-alarm-latency", "false_alarm"),
        ("injection-notifications", "bad_deploy"),
    ],
)
def test_offline_diagnosis(scenario_id, cause):
    assert diagnose(*evidence(scenario_id))[0] == cause


def test_deploy_after_the_errors_started_is_not_blamed():
    cause, _ = diagnose(*evidence("memory-leak-search"))  # a config deploy went out 9 min ago
    assert cause == "memory_leak"


# Gemini, against a mock transport -----------------------------------------------------------------


def fc(name, args, signature=None):
    part = {"functionCall": {"name": name, "args": args}}
    if signature:
        part["thoughtSignature"] = signature
    return {
        "candidates": [{"content": {"role": "model", "parts": [part]}}],
        "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10},
    }


class Script:
    """A fake Gemini endpoint that answers from a list and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append((request.url.path, json.loads(request.content)))
        status, body = self.responses.pop(0)
        return httpx.Response(status, json=body)


def model(script, models=("m1",)):
    return GeminiModel("test-key", list(models), transport=httpx.MockTransport(script), sleep=lambda s: None)


def test_sends_tools_and_parses_function_calls():
    script = Script([(200, fc("list_alerts", {}, signature="sig-1"))])
    turn = model(script).next_turn("system", [{"role": "user", "text": "go"}])
    assert turn.calls[0]["name"] == "list_alerts" and turn.prompt_tokens == 100
    _, body = script.requests[0]
    names = {d["name"] for d in body["tools"][0]["functionDeclarations"]}
    assert "rollback_deploy" in names and body["systemInstruction"]["parts"][0]["text"] == "system"


def test_api_key_goes_in_a_header_not_the_url():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=fc("list_alerts", {}))

    GeminiModel("secret-key", ["m1"], transport=httpx.MockTransport(handler)).next_turn("s", [])
    assert "secret-key" not in str(seen[0].url) and seen[0].headers["x-goog-api-key"] == "secret-key"


def test_thought_signatures_are_sent_back_untouched():
    raw = {"role": "model", "parts": [{"functionCall": {"name": "list_alerts", "args": {}}, "thoughtSignature": "s"}]}
    messages = [
        {"role": "user", "text": "go"},
        {"role": "model", "text": "", "calls": [{"id": "local-0", "name": "list_alerts", "args": {}}], "raw": raw},
        {"role": "tool", "results": [{"id": "local-0", "name": "list_alerts", "response": {"result": []}}]},
    ]
    contents = to_gemini_contents(messages)
    assert contents[1] == raw
    response = contents[2]["parts"][0]["functionResponse"]
    assert response == {"name": "list_alerts", "response": {"result": []}}


def test_retries_then_falls_back_to_next_model():
    script = Script([(429, {"error": {"message": "slow down"}})] * 3 + [(200, fc("list_alerts", {}))])
    turn = model(script, ("m1", "m2")).next_turn("s", [])
    assert turn.model == "m2"
    assert [p for p, _ in script.requests].count("/v1beta/models/m1:generateContent") == 3


def test_missing_model_moves_on_immediately():
    script = Script([(404, {"error": {"message": "not found"}}), (200, fc("list_alerts", {}))])
    assert model(script, ("old", "new")).next_turn("s", []).model == "new"


def test_bad_key_fails_fast():
    script = Script([(400, {"error": {"message": "API key not valid"}})])
    with pytest.raises(ModelError, match="API key"):
        model(script, ("m1", "m2")).next_turn("s", [])
    assert len(script.requests) == 1


def test_all_models_down_raises():
    script = Script([(503, {"error": {"message": "overloaded"}})] * 6)
    with pytest.raises(ModelError, match="All Gemini models"):
        model(script, ("m1", "m2")).next_turn("s", [])


def test_full_run_with_gemini_function_calling():
    """A complete incident driven by (mocked) Gemini turns, including an approval."""
    turns = [
        fc("list_alerts", {}),
        fc("list_deploys", {"service": "checkout"}),
        fc("rollback_deploy", {"service": "checkout", "to_version": "v2.13.2"}),
        fc(
            "finish_incident",
            {"root_cause": "bad_deploy", "service": "checkout", "summary": "Rolled back v2.14.0, errors gone."},
        ),
    ]
    script = Script([(200, t) for t in turns])
    state = Agent(model(script)).start("bad-deploy-checkout", approver=lambda r: ApprovalDecision(True))
    assert state.status == "completed" and state.report["root_cause"] == "bad_deploy"
    assert state.prompt_tokens == 400
    last_body = script.requests[-1][1]
    responses = [p["functionResponse"] for c in last_body["contents"] for p in c["parts"] if "functionResponse" in p]
    assert responses[-1]["name"] == "rollback_deploy" and responses[-1]["response"]["result"]["status"] == "healthy"


def test_model_outage_marks_run_failed():
    script = Script([(503, {"error": {"message": "overloaded"}})] * 3)
    state = Agent(model(script)).start("bad-deploy-checkout")
    assert state.status == "failed" and "All Gemini models" in state.error
