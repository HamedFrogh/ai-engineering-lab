import pytest

from oncall_agent.environment import load_scenario


@pytest.fixture
def scenario():
    return load_scenario("bad-deploy-checkout")


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ONCALL_HOME", str(tmp_path / ".oncall"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ONCALL_APPROVER_TOKEN", raising=False)
    monkeypatch.delenv("GEMINI_MODELS", raising=False)
