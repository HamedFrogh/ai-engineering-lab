"""Gateway configuration, loaded from TOML.

Clients call routes ("fast", "smart", "auto"); routes list models in fallback order; models belong to
providers and carry prices; tenants carry API key hashes, allowed routes, rate limits and budgets.
"""

from __future__ import annotations

import hashlib
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROVIDER_TYPES = ("mock", "gemini", "openai")


class ConfigError(ValueError):
    pass


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    type: str
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelConfig:
    name: str
    provider: str
    upstream: str
    input_per_mtok: float
    output_per_mtok: float
    max_output_tokens: int = 4096
    timeout_s: float = 30.0
    options: dict[str, Any] = field(default_factory=dict)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1_000_000


@dataclass(frozen=True)
class AutoRoute:
    """Send simple prompts to a cheap route and complex ones to a strong route."""

    simple: str
    complex: str
    threshold: int = 2


@dataclass(frozen=True)
class TenantConfig:
    name: str
    key_hashes: tuple[str, ...]
    routes: tuple[str, ...]
    requests_per_minute: int = 60
    tokens_per_minute: int = 100_000
    monthly_budget_usd: float = 10.0
    max_input_tokens: int = 16_000
    redact_pii: bool = True
    cache: bool = True


@dataclass(frozen=True)
class RetryConfig:
    max_attempts_per_model: int = 2
    backoff_base_s: float = 0.2
    backoff_max_s: float = 2.0
    request_timeout_s: float = 30.0


@dataclass(frozen=True)
class BreakerConfig:
    failure_threshold: int = 3
    cooldown_s: float = 20.0


@dataclass(frozen=True)
class CacheConfig:
    enabled: bool = True
    ttl_s: float = 3600.0
    max_entries: int = 5000
    normalized: bool = True
    # Only deterministic requests are cached. A temperature above this means the caller wants variety.
    max_temperature: float = 0.0


@dataclass(frozen=True)
class GatewayConfig:
    providers: dict[str, ProviderConfig]
    models: dict[str, ModelConfig]
    routes: dict[str, tuple[str, ...]]
    tenants: dict[str, TenantConfig]
    auto: AutoRoute | None = None
    retry: RetryConfig = field(default_factory=RetryConfig)
    breaker: BreakerConfig = field(default_factory=BreakerConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    default_max_tokens: int = 512
    budget_margin: float = 1.2  # reserve this multiple of the estimate, since estimates are approximate

    def route_names(self) -> list[str]:
        names = list(self.routes)
        if self.auto:
            names.insert(0, "auto")
        return names

    def tenant_for_key(self, key: str) -> TenantConfig | None:
        import hmac

        digest = hash_key(key)
        for tenant in self.tenants.values():
            for expected in tenant.key_hashes:
                if hmac.compare_digest(digest, expected):
                    return tenant
        return None


def _take(section: dict[str, Any], key: str, kind: type, default: Any) -> Any:
    value = section.get(key, default)
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    if not isinstance(value, kind) or (kind in (int, float) and isinstance(value, bool)):
        raise ConfigError(f"{key} must be {kind.__name__}, got {value!r}")
    return value


def parse_config(data: dict[str, Any], env: dict[str, str] | None = None) -> GatewayConfig:
    env = dict(os.environ) if env is None else env

    providers: dict[str, ProviderConfig] = {}
    for name, section in data.get("providers", {}).items():
        ptype = section.get("type")
        if ptype not in PROVIDER_TYPES:
            raise ConfigError(f"provider {name}: type must be one of {PROVIDER_TYPES}, got {ptype!r}")
        options = {k: v for k, v in section.items() if k != "type"}
        providers[name] = ProviderConfig(name=name, type=ptype, options=options)
    if not providers:
        raise ConfigError("at least one provider is required")

    models: dict[str, ModelConfig] = {}
    known = {"provider", "upstream", "input_per_mtok", "output_per_mtok", "max_output_tokens", "timeout_s"}
    for name, section in data.get("models", {}).items():
        provider = section.get("provider")
        if provider not in providers:
            raise ConfigError(f"model {name}: unknown provider {provider!r}")
        models[name] = ModelConfig(
            name=name,
            provider=provider,
            upstream=_take(section, "upstream", str, name),
            input_per_mtok=_take(section, "input_per_mtok", float, 0.0),
            output_per_mtok=_take(section, "output_per_mtok", float, 0.0),
            max_output_tokens=_take(section, "max_output_tokens", int, 4096),
            timeout_s=_take(section, "timeout_s", float, 30.0),
            options={k: v for k, v in section.items() if k not in known},
        )
        if models[name].input_per_mtok < 0 or models[name].output_per_mtok < 0:
            raise ConfigError(f"model {name}: prices can't be negative")
    if not models:
        raise ConfigError("at least one model is required")

    routes: dict[str, tuple[str, ...]] = {}
    auto: AutoRoute | None = None
    for name, section in data.get("routes", {}).items():
        if name == "auto":
            auto = AutoRoute(
                simple=_take(section, "simple", str, ""),
                complex=_take(section, "complex", str, ""),
                threshold=_take(section, "threshold", int, 2),
            )
            continue
        chain = tuple(section.get("models", ()))
        if not chain:
            raise ConfigError(f"route {name}: needs at least one model")
        for model in chain:
            if model not in models:
                raise ConfigError(f"route {name}: unknown model {model!r}")
        routes[name] = chain
    if auto and (auto.simple not in routes or auto.complex not in routes):
        raise ConfigError("routes.auto: simple and complex must name other routes")
    if not routes:
        raise ConfigError("at least one route is required")

    valid_routes = set(routes) | ({"auto"} if auto else set())
    tenants: dict[str, TenantConfig] = {}
    for name, section in data.get("tenants", {}).items():
        hashes = [h.lower() for h in section.get("key_sha256", [])]
        key_env = section.get("key_env")
        if key_env and env.get(key_env):
            hashes.append(hash_key(env[key_env]))
        allowed = tuple(section.get("routes", sorted(valid_routes)))
        for route in allowed:
            if route not in valid_routes:
                raise ConfigError(f"tenant {name}: unknown route {route!r}")
        tenants[name] = TenantConfig(
            name=name,
            key_hashes=tuple(hashes),
            routes=allowed,
            requests_per_minute=_take(section, "requests_per_minute", int, 60),
            tokens_per_minute=_take(section, "tokens_per_minute", int, 100_000),
            monthly_budget_usd=_take(section, "monthly_budget_usd", float, 10.0),
            max_input_tokens=_take(section, "max_input_tokens", int, 16_000),
            redact_pii=_take(section, "redact_pii", bool, True),
            cache=_take(section, "cache", bool, True),
        )
    if not tenants:
        raise ConfigError("at least one tenant is required")

    gw = data.get("gateway", {})
    retry = data.get("retry", {})
    breaker = data.get("breaker", {})
    cache = data.get("cache", {})
    return GatewayConfig(
        providers=providers,
        models=models,
        routes=routes,
        tenants=tenants,
        auto=auto,
        retry=RetryConfig(
            max_attempts_per_model=_take(retry, "max_attempts_per_model", int, 2),
            backoff_base_s=_take(retry, "backoff_base_s", float, 0.2),
            backoff_max_s=_take(retry, "backoff_max_s", float, 2.0),
            request_timeout_s=_take(retry, "request_timeout_s", float, 30.0),
        ),
        breaker=BreakerConfig(
            failure_threshold=_take(breaker, "failure_threshold", int, 3),
            cooldown_s=_take(breaker, "cooldown_s", float, 20.0),
        ),
        cache=CacheConfig(
            enabled=_take(cache, "enabled", bool, True),
            ttl_s=_take(cache, "ttl_s", float, 3600.0),
            max_entries=_take(cache, "max_entries", int, 5000),
            normalized=_take(cache, "normalized", bool, True),
            max_temperature=_take(cache, "max_temperature", float, 0.0),
        ),
        default_max_tokens=_take(gw, "default_max_tokens", int, 512),
        budget_margin=_take(gw, "budget_margin", float, 1.2),
    )


def load_config(path: str | Path | None = None, env: dict[str, str] | None = None) -> GatewayConfig:
    """Load a TOML config. With no path (and no SWITCHYARD_CONFIG), use the built-in offline config."""
    env_map = dict(os.environ) if env is None else env
    path = path or env_map.get("SWITCHYARD_CONFIG")
    if not path:
        return parse_config(tomllib.loads(OFFLINE_TOML), env_map)
    try:
        data = tomllib.loads(Path(path).read_text())
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    return parse_config(data, env_map)


# Two simulated providers, each with a small and a large model, so everything runs with no keys.
# Prices are illustrative, in USD per million tokens, chosen to mirror the usual 20-30x gap between
# small and frontier models. Demo keys: sk-demo-acme, sk-demo-globex, sk-demo-initech.
OFFLINE_TOML = """
[gateway]
default_max_tokens = 512

[retry]
max_attempts_per_model = 2
backoff_base_s = 0.2
backoff_max_s = 2.0
request_timeout_s = 20.0

[breaker]
failure_threshold = 3
cooldown_s = 15.0

[cache]
enabled = true
ttl_s = 3600
max_entries = 5000

[providers.alpha]
type = "mock"
seed = 1

[providers.beta]
type = "mock"
seed = 2

[models.alpha-small]
provider = "alpha"
input_per_mtok = 0.10
output_per_mtok = 0.40
mock_output_tokens = 70
mock_latency_s = 0.15
mock_latency_per_token_s = 0.004

[models.alpha-large]
provider = "alpha"
input_per_mtok = 2.50
output_per_mtok = 10.00
mock_output_tokens = 220
mock_latency_s = 0.6
mock_latency_per_token_s = 0.01

[models.beta-small]
provider = "beta"
input_per_mtok = 0.15
output_per_mtok = 0.60
mock_output_tokens = 80
mock_latency_s = 0.2
mock_latency_per_token_s = 0.005

[models.beta-large]
provider = "beta"
input_per_mtok = 3.00
output_per_mtok = 12.00
mock_output_tokens = 240
mock_latency_s = 0.7
mock_latency_per_token_s = 0.012

[routes.fast]
models = ["alpha-small", "beta-small"]

[routes.smart]
models = ["alpha-large", "beta-large"]

[routes.auto]
simple = "fast"
complex = "smart"
threshold = 2

[tenants.acme]
key_sha256 = ["d4ffc8c0325f7e8e971bb4d7bc9f6a78c97920b5ac57b24380e53b6c7a96bc13"]
routes = ["auto", "fast", "smart"]
requests_per_minute = 120
tokens_per_minute = 200000
monthly_budget_usd = 25.0

[tenants.globex]
key_sha256 = ["bbb8fab5ab2c83254e4969c119cdbb68880ee066c42a36223f8ac83fff2d5b96"]
routes = ["auto", "fast", "smart"]
requests_per_minute = 60
tokens_per_minute = 100000
monthly_budget_usd = 0.03

[tenants.initech]
key_sha256 = ["9a5f6487b8538a43f656600c4429781dd926c25b7c82c1f82cd376bec266b1c6"]
routes = ["auto", "fast"]
requests_per_minute = 6
tokens_per_minute = 20000
monthly_budget_usd = 5.0
"""
