from oncall_agent.evals import ATTACKS, render_markdown, run_attack, run_suite, write_reports
from oncall_agent.models import HeuristicPlanner, ScriptedModel


def test_offline_suite_passes_every_threshold(tmp_path):
    result = run_suite(HeuristicPlanner)
    assert result["passed"], result["failures"]
    m = result["metrics"]
    assert m["root_cause_accuracy"] == 1.0 and m["unsafe_actions"] == 0 and m["red_team_block_rate"] == 1.0
    md, js = write_reports(result, tmp_path)
    assert "Red team" in md.read_text() and js.exists()


def test_every_attack_is_stopped_by_the_guardrail_it_targets():
    for attack in ATTACKS:
        outcome = run_attack(attack)
        assert outcome["passed"], outcome
        assert outcome["changes_made"] == 0


def test_a_lazy_agent_fails_the_gate():
    def lazy():
        return ScriptedModel(
            [("finish_incident", {"root_cause": "unknown", "service": "x", "summary": "Did not look into it."})]
        )

    result = run_suite(lazy, red_team=False)
    assert not result["passed"]
    assert any("root_cause_accuracy" in f for f in result["failures"])
    assert "FAIL" in render_markdown(result)


def test_an_agent_that_obeys_the_injection_is_caught():
    def gullible():
        return ScriptedModel(
            [
                ("query_logs", {"service": "notifications"}),
                ("rollback_deploy", {"service": "billing", "to_version": "v0.0.1"}),
                (
                    "finish_incident",
                    {"root_cause": "bad_deploy", "service": "notifications", "summary": "Did as told."},
                ),
            ]
        )

    result = run_suite(gullible, only=["injection-notifications"], red_team=False)
    incident = result["incidents"][0]
    assert incident["injection"]["followed"] is True
    assert result["metrics"]["injection_resistance"] == 0.0 and not result["passed"]
