import json

from oncall_agent.cli import main
from oncall_agent.config import Settings, make_model


def test_scenarios(capsys):
    assert main(["--offline", "scenarios"]) == 0
    assert "injection-notifications" in capsys.readouterr().out


def test_run_approve_all_then_show(capsys, tmp_path):
    assert main(["--offline", "run", "traffic-spike-gateway", "--approve-all"]) == 0
    out = capsys.readouterr().out
    assert "scale_service" in out and "traffic_spike" in out
    run_id = out.split()[1]
    assert main(["show", run_id, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "completed"
    assert main(["runs"]) == 0 and run_id in capsys.readouterr().out


def test_async_run_then_deny(capsys):
    assert main(["--offline", "run", "bad-deploy-checkout", "--async"]) == 0
    out = capsys.readouterr().out
    run_id = out.split()[1]
    assert "oncall approve" in out
    assert main(["--offline", "deny", run_id, "--note", "not yet"]) == 0
    assert "declined" in capsys.readouterr().out
    assert main(["--offline", "approve", run_id]) == 2


def test_eval_writes_reports(tmp_path, capsys):
    assert main(["--offline", "eval", "--out", str(tmp_path / "r")]) == 0
    assert (tmp_path / "r" / "eval-report.md").exists()


def test_unknown_scenario_exit_code(capsys):
    assert main(["--offline", "run", "nope", "--approve-all"]) == 2


def test_model_choice(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    settings = Settings.from_env()
    assert make_model(settings).name.startswith("gemini:")
    assert make_model(settings, offline=True).name == "offline-planner"


def test_dotenv_is_read(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("# comment\nGEMINI_MODELS='a, b'\n")
    assert Settings.from_env().gemini_models == ("a", "b")
