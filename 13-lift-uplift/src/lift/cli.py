"""lift: experiment, check, train, decide, serve."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lift", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("experiment", help="the benchmark: pilot, five learners, rollout, biased campaign log")
    e.add_argument("--write", action="store_true", help="write artifacts/report.json and report.md")
    e.add_argument("--check", action="store_true", help="exit 1 if any gate fails")
    sub.add_parser("check", help="check the committed report against the gates")
    t = sub.add_parser("train", help="train the chosen learner on a pilot and save artifacts/model.pkl")
    t.add_argument("--learner", default=None, help="s_learner, t_learner, x_learner or dr_learner")
    d = sub.add_parser("decide", help="decide for one customer, given as JSON")
    d.add_argument("customer", help='e.g. \'{"tenure_months": 30, "orders_12m": 2, ...}\'')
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

        m = train(a.learner)
        MODEL_PATH.parent.mkdir(exist_ok=True)
        MODEL_PATH.write_bytes(pickle.dumps(m))
        print(f"saved {m.name} to {MODEL_PATH}")
        return 0
    if a.cmd == "decide":
        from fastapi.testclient import TestClient

        from .service import create_app

        r = TestClient(create_app()).post("/v1/decide", json=json.loads(a.customer))
        print(json.dumps(r.json(), indent=2))
        return 0 if r.status_code == 200 else 1
    import uvicorn

    from .service import create_app

    uvicorn.run(create_app(), host="0.0.0.0", port=a.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
