"""conduit: simulate, process, bench, check, serve."""

from __future__ import annotations

import argparse
import json
import os
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="conduit", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate", help="write one simulated hour of clickstream to a log")
    s.add_argument("--log", default="data/log")
    s.add_argument("--events", type=int, default=100_000)
    p = sub.add_parser("process", help="process a log into a results database")
    p.add_argument("--log", default="data/log")
    p.add_argument("--db", default="data/results.db")
    p.add_argument("--mode", default="exactly_once", choices=["at_most_once", "at_least_once", "exactly_once"])
    p.add_argument("--checkpoint-every", type=int, default=5)
    p.add_argument("--crash-at", type=int, default=0, help="die with exit code 137 after this many batches")
    b = sub.add_parser("bench", help="crash every delivery guarantee and check results against a batch rerun")
    b.add_argument("--write", action="store_true", help="write artifacts/report.json and report.md")
    b.add_argument("--check", action="store_true", help="exit 1 if any gate fails")
    sub.add_parser("check", help="check the committed report against the gates")
    v = sub.add_parser("serve", help="run the HTTP API")
    v.add_argument("--port", type=int, default=8000)
    v.add_argument("--data", default="data/service")
    a = ap.parse_args(argv)

    if a.cmd == "simulate":
        from .simulate import simulate

        print(json.dumps(simulate(a.log, n_events=a.events), indent=2))
        return 0
    if a.cmd == "process":
        return _process(a)
    if a.cmd in ("bench", "check"):
        from . import report

        if a.cmd == "bench":
            from .bench import run

            r = run()
            if a.write:
                report.write(r)
        else:
            r = report.load()
        print(report.markdown(r))
        failed = [k for k, ok in report.gates(r).items() if not ok]
        if failed and (a.cmd == "check" or a.check):
            print("FAILED gates: " + "; ".join(failed), file=sys.stderr)
            return 1
        return 0
    if a.cmd == "serve":
        import uvicorn

        from .service import create_app

        uvicorn.run(create_app(a.data), host="0.0.0.0", port=a.port, log_level="warning")
        return 0
    return 2


def _process(a: argparse.Namespace) -> int:
    from pathlib import Path

    from .log import Log
    from .processor import Config, Processor
    from .sink import Sink

    Path(a.db).parent.mkdir(parents=True, exist_ok=True)
    count = 0

    def hook(phase: str) -> None:
        nonlocal count
        count += 1
        if a.crash_at and count >= a.crash_at:
            os._exit(137)  # no cleanup, no flush: the way a killed process ends

    pr = Processor(Log(a.log), Sink(a.db), Config(mode=a.mode, checkpoint_every=a.checkpoint_every), hook=hook)
    pr.run()
    pr.sink.close()
    print(json.dumps(pr.stats()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
