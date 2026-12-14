"""ledger: experiment, check, train, features, registry, serve."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ledger", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("experiment", help="the leakage benchmark: three ways to build a training set")
    e.add_argument("--write", action="store_true", help="write artifacts/report.json and report.md")
    e.add_argument("--check", action="store_true", help="exit 1 if any gate fails")
    sub.add_parser("check", help="check the committed report against the gates")
    sub.add_parser("train", help="train the model on point-in-time features and save artifacts/model.pkl")
    f = sub.add_parser("features", help="a customer's features as of a past day (time travel)")
    f.add_argument("customer", type=int)
    f.add_argument("--day", type=float, required=True)
    f.add_argument("--mode", default="pit", choices=["pit", "event_time", "snapshot"])
    sub.add_parser("registry", help="list sources, aggregates and features")
    s = sub.add_parser("serve", help="run the HTTP API")
    s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    if a.cmd in ("experiment", "check"):
        from . import report

        if a.cmd == "experiment":
            from .experiment import run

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
    if a.cmd == "train":
        import pickle

        from .service import MODEL_PATH, train
        from .simulate import DAY, DAYS, simulate

        MODEL_PATH.parent.mkdir(exist_ok=True)
        MODEL_PATH.write_bytes(pickle.dumps(train(simulate(), DAYS * DAY)))
        print(f"saved {MODEL_PATH}")
        return 0
    if a.cmd == "features":
        import numpy as np

        from .offline import OfflineStore
        from .registry import DAY, FEATURES
        from .simulate import simulate

        x = OfflineStore(simulate()).features(np.array([a.customer]), np.array([int(a.day * DAY)]), a.mode)[0]
        for name, v in zip(FEATURES, x, strict=True):
            print(f"{name:20s} {v:10.2f}")
        return 0
    if a.cmd == "registry":
        from .registry import AGGREGATES, FEATURES, SOURCES, validate

        for s in SOURCES.values():
            print(f"source {s.name:13s} owner {s.owner:14s} {s.freshness}")
        for ag in AGGREGATES:
            win = f"{ag.window_days}d" if ag.window_days else "all"
            print(f"aggregate {ag.name:19s} {ag.op:5s} {ag.source:13s} window {win:4s} filter {ag.where}")
        print(json.dumps(FEATURES, indent=2))
        problems = validate()
        print("valid" if not problems else "\n".join(problems))
        return 1 if problems else 0
    if a.cmd == "serve":
        import uvicorn

        from .service import create_app

        uvicorn.run(create_app(), host="0.0.0.0", port=a.port, log_level="warning")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
