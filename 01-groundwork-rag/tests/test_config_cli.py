import json
import os

import pytest

from groundwork.cli import main
from groundwork.config import DEFAULT_MODELS, ConfigError, Settings, load_dotenv

from .conftest import GOLDEN, SAMPLE_DOCS


def test_defaults_are_offline():
    settings = Settings.from_env({})
    assert not settings.online and settings.gemini_models == DEFAULT_MODELS


def test_env_parsing_and_validation():
    s = Settings.from_env({"GEMINI_API_KEY": " k ", "GEMINI_MODELS": "a, b,", "GROUNDWORK_TOP_K": "7"})
    assert s.online and s.gemini_api_key == "k" and s.gemini_models == ("a", "b") and s.top_k == 7
    with pytest.raises(ConfigError):
        Settings.from_env({"GROUNDWORK_TOP_K": "zero"})
    with pytest.raises(ConfigError):
        Settings.from_env({"GROUNDWORK_MIN_COVERAGE": "2"})
    with pytest.raises(ConfigError):
        Settings.from_env({"GROUNDWORK_CHUNK_WORDS": "50", "GROUNDWORK_CHUNK_OVERLAP": "50"})


def test_load_dotenv_does_not_override(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nexport GW_TEST_A="quoted"\nGW_TEST_B=new\n', encoding="utf-8")
    monkeypatch.delenv("GW_TEST_A", raising=False)
    monkeypatch.setenv("GW_TEST_B", "kept")
    load_dotenv(env)
    assert os.environ["GW_TEST_A"] == "quoted" and os.environ["GW_TEST_B"] == "kept"


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no stray .env is read
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROUNDWORK_DOCS", str(SAMPLE_DOCS))
    monkeypatch.setenv("GROUNDWORK_INDEX", str(tmp_path / "index.json"))
    monkeypatch.setenv("GROUNDWORK_TRACES", str(tmp_path / "traces.jsonl"))
    return tmp_path


def test_cli_index_ask_traces(cli_env, capsys):
    assert main(["index"]) == 0
    assert main(["ask", "--json", "How often are service credentials rotated?"]) == 0
    out = capsys.readouterr().out
    assert "90 days" in json.loads(out[out.index("{") :])["answer"]
    assert main(["traces"]) == 0
    assert '"requests": 1' in capsys.readouterr().out


def test_cli_eval_writes_report_and_gates(cli_env):
    assert main(["eval", "--offline", "--golden", str(GOLDEN), "--out", str(cli_env / "r")]) == 0
    assert (cli_env / "r" / "eval-report.md").is_file()
    strict = cli_env / "strict.json"
    strict.write_text('{"fact_recall": 1.01}', encoding="utf-8")
    assert (
        main(
            [
                "eval",
                "--offline",
                "--golden",
                str(GOLDEN),
                "--out",
                str(cli_env / "r2"),
                "--thresholds",
                str(strict),
            ]
        )
        == 1
    )


def test_cli_reports_bad_input(cli_env, capsys):
    assert main(["--docs", str(cli_env / "missing"), "index"]) == 2
    assert "not found" in capsys.readouterr().err
