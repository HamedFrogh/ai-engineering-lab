"""Command line: serve the gateway, send a test request, run the benchmark, hash a key."""

from __future__ import annotations

import argparse
import json
import sys

from .config import ConfigError, hash_key, load_config


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api import create_app
    from .gateway import Gateway

    config = load_config(args.config)
    app = create_app(Gateway(config, ledger_path=args.ledger))
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _chat(args: argparse.Namespace) -> int:
    from .gateway import Gateway
    from .types import ChatMessage, ChatRequest, GatewayError

    gateway = Gateway(load_config(args.config))
    request = ChatRequest(
        model=args.route,
        messages=[ChatMessage(role="user", content=args.prompt)],
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    for n in range(args.repeat):
        try:
            result = gateway.handle(args.key, request)
        except GatewayError as error:
            print(f"error {error.status} {error.code}: {error.message}", file=sys.stderr)
            return 1
        why = f" ({result.complexity.label}: {'; '.join(result.complexity.reasons)})" if result.complexity else ""
        attempts = " -> ".join(f"{a.model}:{a.outcome}" for a in result.attempts) or "none"
        print(f"[{n + 1}] route {result.route}{why}")
        print(
            f"    model {result.model} · cache {result.cache} · cost ${result.cost_usd:.6f} · "
            f"{result.latency_s * 1000:.0f} ms · attempts {attempts}"
        )
        if result.redactions:
            print(f"    redacted before sending: {result.redactions}")
        print(f"    {result.completion.text}")
    return 0


def _bench(args: argparse.Namespace) -> int:
    from .bench import Scenario, render_markdown, run_bench, write_report

    report = run_bench(Scenario(requests=args.requests, seed=args.seed))
    print(render_markdown(report))
    if args.out:
        md, js = write_report(report, args.out)
        print(f"wrote {md} and {js}")
    if report["failed_checks"] and not args.no_gate:
        print("benchmark gate failed: " + "; ".join(report["failed_checks"]), file=sys.stderr)
        return 1
    return 0


def _routes(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    out = {
        "routes": {name: list(chain) for name, chain in config.routes.items()},
        "auto": None if not config.auto else config.auto.__dict__,
        "models": {
            n: {"provider": m.provider, "upstream": m.upstream, "usd_per_mtok": [m.input_per_mtok, m.output_per_mtok]}
            for n, m in config.models.items()
        },
        "tenants": {
            n: {"routes": list(t.routes), "budget_usd": t.monthly_budget_usd} for n, t in config.tenants.items()
        },
    }
    print(json.dumps(out, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="switchyard", description="An OpenAI-compatible LLM gateway.")
    parser.add_argument("--config", help="TOML config (default: $SWITCHYARD_CONFIG, else the built-in offline one)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="run the HTTP gateway")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--ledger", default=".switchyard/usage.jsonl", help="JSONL usage log ('' to disable)")
    p.set_defaults(func=_serve)

    p = sub.add_parser("chat", help="send one request through the gateway in-process")
    p.add_argument("prompt")
    p.add_argument("--key", default="sk-demo-acme")
    p.add_argument("--route", default="auto")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--repeat", type=int, default=1, help="send it N times (shows the cache)")
    p.set_defaults(func=_chat)

    p = sub.add_parser("bench", help="run the load test and check thresholds")
    p.add_argument("--requests", type=int, default=600)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default=None, help="write benchmark.md and benchmark.json here")
    p.add_argument("--no-gate", action="store_true", help="always exit 0")
    p.set_defaults(func=_bench)

    p = sub.add_parser("routes", help="print routes, models and tenants from the config")
    p.set_defaults(func=_routes)

    p = sub.add_parser("hash-key", help="print the sha256 of an API key, for a tenant's key_sha256")
    p.add_argument("key")
    p.set_defaults(func=lambda a: print(hash_key(a.key)) or 0)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except ConfigError as error:
        print(f"config error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
