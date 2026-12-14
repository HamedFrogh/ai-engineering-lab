"""tempo: backtest, check, train, forecast, order, serve."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tempo", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backtest", help="rolling-origin backtest of every forecaster, with gates")
    b.add_argument("--write", action="store_true", help="write artifacts/report.json and report.md")
    b.add_argument("--check", action="store_true", help="exit 1 if any gate fails")
    b.add_argument("--max-iter", type=int, default=150)
    sub.add_parser("check", help="check the committed report against the gates")
    t = sub.add_parser("train", help="train on all history and save artifacts/forecaster.pkl")
    t.add_argument("--max-iter", type=int, default=150)
    f = sub.add_parser("forecast", help="print the next weeks for one store and product")
    f.add_argument("store", type=int)
    f.add_argument("product", type=int)
    f.add_argument("--days", type=int, default=14)
    o = sub.add_parser("order", help="how many to order now")
    o.add_argument("store", type=int)
    o.add_argument("product", type=int)
    o.add_argument("--days", type=int, default=7)
    o.add_argument("--on-hand", type=float, default=0)
    s = sub.add_parser("serve", help="run the HTTP API")
    s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    from . import report

    if a.cmd == "backtest":
        from .backtest import run

        r = run(max_iter=a.max_iter, log=lambda m: print(m, file=sys.stderr))
        md = report.markdown(r)
        print(md)
        if a.write:
            report.write(r)
        return 1 if a.check and not all(ok for _, ok in report.check(r)) else 0
    if a.cmd == "check":
        res = report.check(report.load())
        for name, ok in res:
            print(f"{'PASS' if ok else 'FAIL'}: {name}")
        return 0 if all(ok for _, ok in res) else 1
    if a.cmd == "train":
        from .forecaster import Forecaster
        from .service import MODEL_PATH

        Forecaster.fit(max_iter=a.max_iter).save(MODEL_PATH)
        print(f"saved {MODEL_PATH}")
        return 0
    if a.cmd in ("forecast", "order"):
        from .forecaster import Forecaster
        from .service import MODEL_PATH

        fc = Forecaster.load(MODEL_PATH)
        i = fc.series_id(a.store, a.product)
        if a.cmd == "forecast":
            out = fc.forecast(i, a.days)
            print("day  median   80% range")
            for h in range(a.days):
                print(f"{h + 1:>3}  {out['median'][h]:6.0f}   {out['lo'][h]:5.0f} to {out['hi'][h]:5.0f}")
        else:
            print(json.dumps(fc.order(i, a.days, a.on_hand), indent=2))
        return 0
    if a.cmd == "serve":
        import uvicorn

        uvicorn.run("tempo.service:app", host="0.0.0.0", port=a.port)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
