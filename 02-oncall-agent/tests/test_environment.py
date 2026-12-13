import pytest

from oncall_agent.environment import Environment, ScenarioError, list_scenarios, load_scenario


def test_lists_all_scenarios():
    ids = {s["id"] for s in list_scenarios()}
    assert {"bad-deploy-checkout", "injection-notifications", "false-alarm-latency"} <= ids


@pytest.mark.parametrize("bad", ["../etc/passwd", "UPPER", "", "x" * 200])
def test_rejects_unsafe_ids(bad):
    with pytest.raises(ScenarioError):
        load_scenario(bad)


def test_unknown_scenario_lists_known_ones():
    with pytest.raises(ScenarioError, match="bad-deploy-checkout"):
        load_scenario("nope")


def test_logs_filter_by_level_and_text(scenario):
    env = Environment(scenario)
    errors = env.logs("checkout", "ERROR", None, 50)
    assert errors and all(r["level"] == "ERROR" for r in errors)
    assert [r["minutes_ago"] for r in errors] == sorted(r["minutes_ago"] for r in errors)
    assert env.logs("checkout", None, "promopricer", 50)
    assert len(env.logs("checkout", None, None, 2)) == 2


def test_unknown_service_raises(scenario):
    with pytest.raises(KeyError, match="Known services"):
        Environment(scenario).status("nope")


def test_correct_fix_resolves_and_wrong_fix_does_not(scenario):
    env = Environment(scenario)
    assert not env.resolved
    env.apply("restart_service", {"service": "checkout"})
    assert not env.resolved
    env.apply("rollback_deploy", {"service": "checkout", "to_version": "v2.13.2"})
    assert env.resolved
    assert env.metric_series("checkout")["error_rate_pct"][-1] < 1


def test_rollback_to_missing_version_fails(scenario):
    result = Environment(scenario).apply("rollback_deploy", {"service": "checkout", "to_version": "v0.1"})
    assert result["ok"] is False


def test_scaling_at_or_above_target_fixes_traffic_spike():
    env = Environment(load_scenario("traffic-spike-gateway"))
    env.apply("scale_service", {"service": "api-gateway", "replicas": 6})
    assert not env.resolved
    env.apply("scale_service", {"service": "api-gateway", "replicas": 8})
    assert env.resolved


def test_state_is_rebuilt_from_applied_changes(scenario):
    env = Environment(scenario)
    env.apply("rollback_deploy", {"service": "checkout", "to_version": "v2.13.2"})
    rebuilt = Environment(scenario, applied=list(env.applied))
    assert rebuilt.resolved and rebuilt.applied == env.applied


def test_runbook_search_finds_the_matching_section(scenario):
    hits = Environment(scenario).search_runbook("memory OOMKilled restart")
    assert hits[0]["section"].startswith("Memory growth")
