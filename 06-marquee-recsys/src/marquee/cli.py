"""marquee build | recommend | serve | info"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import ARTIFACTS, Config, run, ship
from .world import GENRES


def _build(args: argparse.Namespace) -> int:
    cfg = Config()
    if args.quick:
        cfg = Config(users=1500, items=600, ranker_users=800, ann_items=20_000, ann_queries=100, aa_splits=100)
    report = run(cfg, Path(args.out), log=print if args.verbose else (lambda *_: None))
    print((Path(args.out) / "report.md").read_text())
    failed = [k for k, g in report["gates"].items() if not g["passed"]]
    if args.ship and not args.quick:
        ship(Path(args.out))
        print(f"shipped to {ARTIFACTS}")
    if failed and not args.quick:
        print("gates failed: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


def _recommend(args: argparse.Namespace) -> int:
    from .rank import Context, Ranker, recommend

    ctx = Context.load(ARTIFACTS / "model.npz")
    ranker = Ranker.load(ARTIFACTS / "ranker.npz")
    if args.items:
        profile = ctx.profile_from_items(args.items)
        print("new user who watched: " + ", ".join(f"{i} ({GENRES[ctx.item_genre[i]]})" for i in args.items))
    else:
        profile = ctx.profile(args.user)
        recent = ", ".join(f"{i} ({GENRES[ctx.item_genre[i]]})" for i in profile.recent)
        print(f"user {args.user}, {len(profile.seen)} watches, most recent: {recent}")
    for label, rk in (("ALS only", None), ("re-ranked", ranker)):
        recs = recommend(ctx, rk, profile, args.k)
        print(f"  {label:<10} " + ", ".join(f"{i} ({GENRES[ctx.item_genre[i]]})" for i in recs))
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("marquee.service:app", host=args.host, port=args.port)
    return 0


def _info(_: argparse.Namespace) -> int:
    r = json.loads((ARTIFACTS / "report.json").read_text())
    for name, m in r["offline"].items():
        print(f"{name:<26} nDCG@10 {m['ndcg@10']:.4f}  recall@10 {m['recall@10']:.2%}")
    c = r["ab"]["cuped"]
    print(
        f"A/B lift {c['lift']:+.1%} (p {c['p_value']:.2g}), "
        f"CUPED variance cut {r['ab']['cuped_variance_reduction']:.0%}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="marquee", description="Two-stage recommender with offline and online evaluation.")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="simulate, train, evaluate, benchmark, A/B test, check the gates")
    b.add_argument("--quick", action="store_true", help="small run for smoke tests (gates not enforced)")
    b.add_argument("--out", default="reports")
    b.add_argument("--ship", action="store_true", help="copy the model and report into artifacts/")
    b.add_argument("-v", "--verbose", action="store_true")
    b.set_defaults(fn=_build)
    r = sub.add_parser("recommend", help="show ALS vs re-ranked recommendations")
    r.add_argument("--user", type=int, default=0)
    r.add_argument("--items", type=int, nargs="*", help="recent watches of a new user (cold start)")
    r.add_argument("-k", type=int, default=8)
    r.set_defaults(fn=_recommend)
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
