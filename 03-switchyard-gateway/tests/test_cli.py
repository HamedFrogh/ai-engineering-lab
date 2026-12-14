from __future__ import annotations

import json

from switchyard.cli import main
from switchyard.config import hash_key


def test_hash_key(capsys):
    assert main(["hash-key", "abc"]) == 0
    assert capsys.readouterr().out.strip() == hash_key("abc")


def test_routes(capsys):
    assert main(["routes"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["routes"]["fast"] == ["alpha-small", "beta-small"] and out["auto"]["complex"] == "smart"


def test_chat_and_errors(capsys, monkeypatch):
    monkeypatch.setattr("switchyard.clock.RealClock.sleep", lambda self, s: None)
    assert main(["chat", "What is JSON?", "--repeat", "2"]) == 0
    out = capsys.readouterr().out
    assert "cache miss" in out and "cache exact" in out
    assert main(["chat", "hi", "--key", "sk-demo-initech", "--route", "smart"]) == 1
    assert "route_not_allowed" in capsys.readouterr().err


def test_bad_config_path(capsys):
    assert main(["--config", "/nope.toml", "routes"]) == 2
    assert "config error" in capsys.readouterr().err


def test_bench_small(tmp_path, capsys):
    code = main(["bench", "--requests", "120", "--out", str(tmp_path), "--no-gate"])
    assert code == 0 and (tmp_path / "benchmark.md").exists()
