from __future__ import annotations

import pytest

from switchyard.config import ConfigError, hash_key, load_config, parse_config

MINIMAL = {
    "providers": {"p": {"type": "mock"}},
    "models": {"m": {"provider": "p", "input_per_mtok": 1, "output_per_mtok": 2}},
    "routes": {"r": {"models": ["m"]}},
    "tenants": {"t": {"key_sha256": [hash_key("k")]}},
}


def test_offline_config_loads_and_resolves_demo_keys():
    config = load_config(env={})
    assert config.route_names() == ["auto", "fast", "smart"]
    assert config.tenant_for_key("sk-demo-acme").name == "acme"
    assert config.tenant_for_key("sk-demo-initech").routes == ("auto", "fast")
    assert config.tenant_for_key("nope") is None


def test_minimal_config_defaults():
    config = parse_config(MINIMAL, env={})
    assert config.tenants["t"].routes == ("r",)
    assert config.models["m"].upstream == "m"
    assert config.models["m"].cost(1_000_000, 1_000_000) == pytest.approx(3.0)


def test_key_from_environment_variable():
    data = {**MINIMAL, "tenants": {"t": {"key_env": "MY_KEY"}}}
    config = parse_config(data, env={"MY_KEY": "secret-123"})
    assert config.tenant_for_key("secret-123").name == "t"
    assert parse_config(data, env={}).tenant_for_key("secret-123") is None


@pytest.mark.parametrize(
    "patch, message",
    [
        ({"providers": {"p": {"type": "carrier-pigeon"}}}, "type must be one of"),
        ({"models": {"m": {"provider": "ghost"}}}, "unknown provider"),
        ({"routes": {"r": {"models": ["ghost"]}}}, "unknown model"),
        ({"routes": {"r": {"models": []}}}, "at least one model"),
        ({"routes": {"r": {"models": ["m"]}, "auto": {"simple": "r", "complex": "x"}}}, "routes.auto"),
        ({"tenants": {"t": {"routes": ["ghost"]}}}, "unknown route"),
        ({"models": {"m": {"provider": "p", "input_per_mtok": -1}}}, "negative"),
        ({"models": {"m": {"provider": "p", "input_per_mtok": "cheap"}}}, "must be float"),
        ({"tenants": {}}, "at least one tenant"),
    ],
)
def test_invalid_configs_are_rejected(patch, message):
    with pytest.raises(ConfigError, match=message):
        parse_config({**MINIMAL, **patch}, env={})


def test_load_config_from_file(tmp_path):
    path = tmp_path / "gw.toml"
    path.write_text(
        '[providers.p]\ntype = "mock"\n[models.m]\nprovider = "p"\n[routes.r]\nmodels = ["m"]\n'
        '[tenants.t]\nkey_sha256 = ["' + hash_key("k") + '"]\n'
    )
    assert load_config(path, env={}).tenant_for_key("k").name == "t"
    assert load_config(env={"SWITCHYARD_CONFIG": str(path)}).routes == {"r": ("m",)}
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.toml", env={})
    (tmp_path / "bad.toml").write_text("this is = = not toml")
    with pytest.raises(ConfigError):
        load_config(tmp_path / "bad.toml", env={})


def test_example_gemini_config_parses():
    from pathlib import Path

    example = Path(__file__).parent.parent / "configs" / "gemini.example.toml"
    config = load_config(example, env={"GEMINI_API_KEY": "x", "SWITCHYARD_API_KEY": "my-key"})
    assert config.tenant_for_key("my-key") is not None
    assert "auto" in config.route_names()
