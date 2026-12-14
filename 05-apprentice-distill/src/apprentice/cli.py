"""apprentice distill | classify | serve | info"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import ARTIFACTS, Config, run, ship


def _distill(args: argparse.Namespace) -> int:
    cfg = Config(budget=args.budget, step=args.step)
    if args.quick:
        cfg = Config(pool=1500, val=400, budget=600, step=150, per_day=300)
    report = run(
        cfg,
        Path(args.out),
        cache=Path(args.cache) if args.cache else None,
        log=print if args.verbose else (lambda *_: None),
    )
    print((Path(args.out) / "report.md").read_text())
    failed = [k for k, g in report["gates"].items() if not g["passed"]]
    if args.ship and not args.quick:
        ship(Path(args.out))
        print(f"shipped to {ARTIFACTS}")
    if failed and not args.quick:
        print("gates failed: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


def _classify(args: argparse.Namespace) -> int:
    from .service import build_cascade

    cascade = build_cascade()
    texts = args.text or [line.strip() for line in sys.stdin if line.strip()]
    for d in cascade.classify(texts):
        print(f"{d.label:<45} {d.confidence:6.1%}  {d.source:<8} {d.text}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("apprentice.service:app", host=args.host, port=args.port)
    return 0


def _info(_: argparse.Namespace) -> int:
    r = json.loads((ARTIFACTS / "report.json").read_text())
    keys = [
        "teacher",
        "labels_bought",
        "teacher_accuracy",
        "student_accuracy",
        "cascade_accuracy",
        "llm_calls_saved",
        "threshold",
        "student_size_kb",
        "student_ms_per_message",
        "ece_after",
    ]
    for k in keys:
        print(f"{k:<24} {r[k]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="apprentice", description="Distill an LLM classifier into a tiny student.")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("distill", help="label with the LLM, train, calibrate, evaluate, check the gates")
    d.add_argument("--budget", type=int, default=2000, help="LLM labels to buy")
    d.add_argument("--step", type=int, default=250)
    d.add_argument("--quick", action="store_true", help="small run for smoke tests (gates not enforced)")
    d.add_argument("--out", default="reports")
    d.add_argument("--cache", help="JSONL file that caches LLM labels between runs")
    d.add_argument("--ship", action="store_true", help="copy the model and report into artifacts/")
    d.add_argument("-v", "--verbose", action="store_true")
    d.set_defaults(fn=_distill)
    c = sub.add_parser("classify", help="classify messages with the shipped cascade")
    c.add_argument("text", nargs="*", help="messages (default: one per line on stdin)")
    c.set_defaults(fn=_classify)
    s = sub.add_parser("serve", help="run the HTTP service")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=_serve)
    i = sub.add_parser("info", help="headline numbers of the shipped model")
    i.set_defaults(fn=_info)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
