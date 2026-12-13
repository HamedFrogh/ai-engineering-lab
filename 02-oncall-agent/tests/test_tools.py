import pytest
from pydantic import ValidationError

from oncall_agent.tools import TOOLS, Risk, tool_declarations, validation_message


def test_every_production_change_needs_approval():
    for name in ("rollback_deploy", "restart_service", "scale_service"):
        assert TOOLS[name].risk is Risk.WRITE
    assert TOOLS["post_status_update"].risk is Risk.EXTERNAL
    assert TOOLS["query_logs"].risk is Risk.READ


def test_declarations_have_no_titles_and_skip_empty_parameters():
    declarations = {d["name"]: d for d in tool_declarations()}
    assert "parameters" not in declarations["list_alerts"]
    logs = declarations["query_logs"]["parameters"]
    assert logs["required"] == ["service"]
    assert "title" not in str(logs) and "default" not in logs["properties"]["limit"]
    assert declarations["finish_incident"]["parameters"]["properties"]["root_cause"]["enum"][0] == "bad_deploy"


def test_validation_errors_are_readable():
    with pytest.raises(ValidationError) as info:
        TOOLS["scale_service"].parse({"service": "x", "replicas": 500})
    assert "replicas" in validation_message(info.value)


def test_defaults_fill_in():
    args = TOOLS["query_logs"].parse({"service": "checkout"})
    assert args.level == "INFO" and args.limit == 20
