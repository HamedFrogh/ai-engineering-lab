"""Command line: generate, bench, check, serve, train, info."""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from .bench import ARTIFACTS, check_gates, load_models
from .sampling import SamplingParams


def cmd_generate(a) -> int:
    target, draft = load_models()
    ids = target.tok.encode(a.prompt)
    sp = SamplingParams(a.max_tokens, a.temperature, a.top_k, a.seed)
    t = time.perf_counter()
    if a.speculative:
        from .speculative import SpecStats, generate_speculative

        st = SpecStats()
        out = generate_speculative(target, draft, ids, sp, k=a.speculative, stats=st)
        note = f"acceptance {st.acceptance:.0%}, {st.tokens_per_target_call:.2f} tokens per target pass"
    else:
        from .engine import Engine

        eng = Engine(target, num_blocks=16)
        s = eng.add_request(ids, sp, on_token=lambda _s, tok: print(target.tok.decode([tok]), end="", flush=True))
        print(a.prompt, end="", flush=True)
        eng.run()
        out, note = s.output, "paged engine"
        print()
    if a.speculative:
        print(a.prompt + target.tok.decode(out))
    dt = time.perf_counter() - t
    print(f"\n[{len(out)} tokens in {dt:.2f}s, {len(out) / dt:.0f} tok/s, {note}]", file=sys.stderr)
    return 0


def cmd_bench(a) -> int:
    from . import bench

    r = bench.run(quick=a.quick, log=lambda s: print(s, file=sys.stderr, flush=True))
    if a.write:
        bench.write(r)
    print(bench.render_markdown(r))
    failed = [k for k, g in r["gates"].items() if not g["pass"]]
    if failed and a.check:
        print("FAILED gates: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


def cmd_check(a) -> int:
    r = json.loads((ARTIFACTS / "report.json").read_text())
    gates = check_gates(r)
    for k, g in gates.items():
        print(f"{'pass' if g['pass'] else 'FAIL'}  {k} = {g['value']} ({g['limit']})")
    return 0 if all(g["pass"] for g in gates.values()) else 1


def cmd_serve(a) -> int:
    import uvicorn

    from .service import create_app

    uvicorn.run(create_app(), host=a.host, port=a.port)
    return 0


def cmd_train(a) -> int:
    from .model import Config
    from .train import train

    if a.quick:  # smoke test: a tiny model for a few seconds, nothing saved; the loss has to fall well below chance
        _, hist = train(Config(vocab=65, ctx=32, dim=32, heads=2, layers=1), steps=150, batch_size=8, lr=1e-2, every=50)
        chance = float(np.log(65))
        print(f"val loss {hist[-1]['val_loss']} (chance is {chance:.2f})")
        return 0 if hist[-1]["val_loss"] < chance - 0.8 else 1
    print("Full training: python scripts/train_models.py (about 40 minutes on 4 CPU cores)", file=sys.stderr)
    return 2


def cmd_info(a) -> int:
    target, draft = load_models()
    for name, m in (("target", target), ("draft", draft)):
        n = sum(v.size for v in m.params.values())
        hist = json.loads((ARTIFACTS / f"{name}_training.json").read_text())["history"][-1]
        print(f"{name}: {m.cfg}, {n:,} parameters, val loss {hist['val_loss']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ember")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="generate text from a prompt")
    g.add_argument("prompt")
    g.add_argument("--max-tokens", type=int, default=120)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--top-k", type=int, default=0)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--speculative", type=int, default=0, metavar="K", help="draft K tokens per target pass")
    b = sub.add_parser("bench", help="run the benchmarks")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--write", action="store_true", help="write artifacts/report.json and report.md")
    b.add_argument("--check", action="store_true", help="exit 1 if a gate fails")
    sub.add_parser("check", help="check the gates in the shipped report")
    s = sub.add_parser("serve", help="start the HTTP server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    t = sub.add_parser("train", help="training smoke test (--quick)")
    t.add_argument("--quick", action="store_true")
    sub.add_parser("info", help="describe the shipped models")
    a = ap.parse_args(argv)
    return {
        "generate": cmd_generate,
        "bench": cmd_bench,
        "check": cmd_check,
        "serve": cmd_serve,
        "train": cmd_train,
        "info": cmd_info,
    }[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
