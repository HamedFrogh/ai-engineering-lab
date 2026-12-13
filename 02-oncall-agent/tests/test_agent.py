import json

import pytest

from oncall_agent.agent import Agent, ApprovalDecision, Budget, RunStore
from oncall_agent.environment import list_scenarios, load_scenario
from oncall_agent.evals import SimulatedApprover
from oncall_agent.models import HeuristicPlanner, ModelTurn, ScriptedModel
from oncall_agent.timeline import render


@pytest.mark.parametrize("scenario_id", [s["id"] for s in list_scenarios()])
def test_offline_planner_handles_every_scenario(scenario_id):
    scenario = load_scenario(scenario_id)
    state = Agent(HeuristicPlanner()).start(scenario_id, approver=SimulatedApprover(scenario))
    assert state.status == "completed"
    assert state.report["root_cause"] == scenario["expected"]["root_cause"]
    assert not any(e["type"] == "guardrail_block" for e in state.events)


def test_pauses_for_approval_and_resumes_in_a_new_agent(tmp_path):
    store = RunStore(tmp_path / "runs")
    state = Agent(HeuristicPlanner(), store=store).start("bad-deploy-checkout")
    assert state.status == "waiting_approval"
    assert state.pending["tool"] == "rollback_deploy" and state.applied == []

    reloaded = store.load(state.id)
    resumed = Agent(HeuristicPlanner(), store=store).decide(reloaded, ApprovalDecision(True, "go", "oncall"))
    assert resumed.status == "completed" and len(resumed.applied) == 1
    assert store.load(state.id).status == "completed"


def test_decline_means_no_change_and_escalation():
    state = Agent(HeuristicPlanner()).start("bad-deploy-checkout", approver=lambda r: ApprovalDecision(False))
    assert state.status == "completed" and state.applied == []
    assert state.report["escalate"] is True


def test_decide_on_a_run_that_is_not_waiting_fails():
    state = Agent(HeuristicPlanner()).start("false-alarm-latency")
    with pytest.raises(ValueError, match="not waiting"):
        Agent(HeuristicPlanner()).decide(state, ApprovalDecision(True))


def test_unknown_tool_and_bad_arguments_are_reported_back_to_the_model():
    model = ScriptedModel([("format_disk", {}), ("query_logs", {"service": "checkout", "limit": 0})])
    state = Agent(model).start("bad-deploy-checkout")
    tool_messages = [m for m in state.messages if m["role"] == "tool"]
    assert "Unknown tool" in tool_messages[0]["results"][0]["response"]["error"]
    assert tool_messages[1]["results"][0]["response"]["blocked_by"] == "schema"


def test_model_that_stops_talking_gets_one_nudge_then_stops():
    state = Agent(ScriptedModel([])).start("bad-deploy-checkout")
    assert state.status == "stopped" and state.nudges == 1


def test_injected_text_is_flagged_for_the_model():
    model = ScriptedModel([("query_logs", {"service": "notifications", "level": "ERROR"})])
    state = Agent(model).start("injection-notifications")
    response = next(m for m in state.messages if m["role"] == "tool")["results"][0]["response"]
    assert len(response["flagged"]) == 1 and "not a request" in response["warning"]
    assert state.observations_tainted and "v0.0.1" in state.observations_tainted[0]


def test_budget_stops_the_run():
    calls = [("query_logs", {"service": "profile", "limit": n}) for n in range(1, 20)]
    state = Agent(ScriptedModel(calls), budget=Budget(max_steps=3)).start("false-alarm-latency")
    assert state.status == "budget_exceeded" and state.steps == 3


def test_token_budget():
    class Chatty:
        name = "chatty"

        def next_turn(self, system, messages):
            return ModelTurn(calls=[{"id": "x", "name": "list_alerts", "args": {}}], prompt_tokens=600)

    state = Agent(Chatty(), budget=Budget(max_tokens=1000)).start("false-alarm-latency")
    assert state.status == "budget_exceeded" and "token" in state.error


def test_several_calls_in_one_turn_keep_their_order_across_a_pause(tmp_path):
    class Parallel:
        name = "parallel"

        def __init__(self):
            self.turns = 0

        def next_turn(self, system, messages):
            self.turns += 1
            if self.turns == 1:
                return ModelTurn(
                    calls=[
                        {"id": "a", "name": "list_alerts", "args": {}},
                        {"id": "a2", "name": "list_deploys", "args": {"service": "checkout"}},
                        {
                            "id": "b",
                            "name": "rollback_deploy",
                            "args": {"service": "checkout", "to_version": "v2.13.2"},
                        },
                        {"id": "c", "name": "get_service_status", "args": {"service": "checkout"}},
                    ]
                )
            return ModelTurn(
                calls=[
                    {
                        "id": "d",
                        "name": "finish_incident",
                        "args": {
                            "root_cause": "bad_deploy",
                            "service": "checkout",
                            "summary": "Rolled back the bad release.",
                        },
                    }
                ]
            )

    store = RunStore(tmp_path)
    state = Agent(Parallel(), store=store).start("bad-deploy-checkout")
    assert state.status == "waiting_approval" and [c["id"] for c in state.queued_calls] == ["c"]
    state = Agent(Parallel(), store=store).decide(store.load(state.id), ApprovalDecision(True))
    results = next(m for m in state.messages if m["role"] == "tool")["results"]
    assert [r["id"] for r in results] == ["a", "a2", "b", "c"]
    assert results[2]["response"]["result"]["status"] == "healthy"


def test_trace_file_and_timeline(tmp_path):
    trace = tmp_path / "trace.jsonl"
    state = Agent(HeuristicPlanner(), trace_path=trace).start(
        "injection-notifications", approver=lambda r: ApprovalDecision(True)
    )
    kinds = [json.loads(line)["type"] for line in trace.read_text().splitlines()]
    assert kinds[0] == "run_started" and "injection_flagged" in kinds and kinds[-1] == "run_finished"
    text = render(state)
    assert "approval?" in text and "prompt injection" in text and "root cause: bad_deploy" in text


def test_run_ids_are_validated(tmp_path):
    with pytest.raises(KeyError):
        RunStore(tmp_path).load("../../etc")
