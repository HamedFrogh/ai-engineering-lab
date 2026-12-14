"""sentinel: graph machine learning for payment-fraud rings."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys


def _report(args) -> None:
    from . import report

    rep = report.run(tuple(range(args.seeds)))
    if args.write:
        report.write(rep)
    print(report.markdown(rep))
    fails = report.check(rep)
    print("gates:", fails or "all pass")
    if args.check and fails:
        sys.exit(1)


def _check(_) -> None:
    from . import report

    rep = json.loads((report.ARTIFACTS / "report.json").read_text())
    fails = report.check(rep)
    print("committed report:", fails or "all gates pass")
    if fails:
        sys.exit(1)


def _train(args) -> None:
    from .scorer import train_and_save

    print(json.dumps(train_and_save(args.seed, epochs=args.epochs), indent=2))


def _queue(args) -> None:
    from .scorer import Scorer

    sc = Scorer()
    for item in sc.queue(args.limit):
        e = sc.explain(item["account"])
        print(
            f"account {e['account']:6d}  score {e['score']:.3f}  device-mates {len(e['shared_device_with'])}  "
            f"transfer partners {len(e['sent_or_received_from'])}  suspected ring {len(e['suspected_ring']) + 1}"
        )


def _serve(args) -> None:
    import uvicorn

    from .service import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="sentinel", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="train and compare every detector over several simulated worlds")
    r.add_argument("--seeds", type=int, default=3)
    r.add_argument("--write", action="store_true", help="overwrite artifacts/report.*")
    r.add_argument("--check", action="store_true", help="exit non-zero if a gate fails")
    r.set_defaults(fn=_report)
    sub.add_parser("check", help="check the gates on the committed report").set_defaults(fn=_check)
    t = sub.add_parser("train", help="train the serving GraphSAGE and save artifacts/sage.npz")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=None)
    t.set_defaults(fn=_train)
    q = sub.add_parser("queue", help="print the analysts' review queue with evidence")
    q.add_argument("--limit", type=int, default=15)
    q.set_defaults(fn=_queue)
    s = sub.add_parser("serve", help="run the scoring API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=_serve)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
