"""tailor: fine-tune, align and serve LoRA adapters on a small NumPy language model."""

from __future__ import annotations

import os

# One BLAS thread per process: the experiments run several processes side by side, and the models are small.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import sys

import numpy as np


def _generate(args) -> None:
    from .report import load_pool
    from .serve import generate

    pool, m = load_pool()
    name = None if args.adapter == "base" else args.adapter
    if name is not None and name not in pool.adapters:
        sys.exit(f"unknown adapter {name!r}; have: base, {', '.join(pool.names())}")
    if args.sample:
        from . import dpo
        from . import lora as L

        params = pool.base if name is None else L.merge(pool.base, *pool.adapters[name])
        print(dpo.sample(params, m, [args.prompt], args.max_tokens, args.temperature, args.seed)[0])
    else:
        print(generate(pool, m, [(name, args.prompt)], args.max_tokens)[0])


def _train(args) -> None:
    """Quick smoke test: a short LoRA run on one task must learn (loss falls well below where it starts)."""
    from . import lora as L
    from . import tasks as T
    from . import train as R
    from .experiments import base_model

    m = base_model()
    tr, _ = T.words()
    steps = 60 if args.quick else 600
    ad, info = R.sft_lora(
        m, m.params, T.examples(args.task, tr), L.LoRAConfig(rank=8, alpha=16.0), steps, lr=1e-2, log=print
    )
    first, last = np.mean(info["loss"][:5]), np.mean(info["loss"][-5:])
    print(f"loss {first:.2f} -> {last:.2f} in {info['seconds']:.0f}s, adapter {L.n_params(ad):,} params")
    if last > 0.6 * first:
        sys.exit("training did not reduce the loss enough")


def _check(args) -> None:
    from .report import ARTIFACTS, GATES, check, quick_check

    rep = json.loads((ARTIFACTS / "report.json").read_text())
    fails = check(rep)
    print("committed report:", fails if fails else "all gates pass")
    if args.rerun:
        q = quick_check()
        print(json.dumps(q, indent=2))
        for t, em in q["exact_match"].items():
            if em < GATES["task_adapters_min_exact_match"]:
                fails.append(f"shipped {t} adapter scores {em:.2f} on this machine")
        if q["pooled_matches_merged"] < 1.0:
            fails.append("pooled serving differs from merged weights on this machine")
    if fails:
        sys.exit("gate failures: " + "; ".join(fails))


def _experiments(args) -> None:
    from . import experiments, report

    exp = experiments.main(args.workers) if not args.report_only else None
    rep = report.build(exp)
    report.write(rep)
    print(report.markdown(rep))
    fails = report.check(rep)
    print("gates:", fails if fails else "all pass")


def _serve(args) -> None:
    import uvicorn

    from .service import create_app

    uvicorn.run(create_app(args.window_ms), host=args.host, port=args.port, log_level="warning")


def _info(_) -> None:
    from . import lora as L
    from .report import load_pool

    pool, m = load_pool()
    print(f"base: {L.n_params(m.params):,} params, {L.nbytes(m.params) / 1e6:.2f} MB fp32")
    for n in pool.names():
        ad, lc = pool.adapters[n]
        print(f"  {n:9s} rank {lc.rank}  {L.n_params(ad):,} params  {L.nbytes(ad) / 1e3:.0f} kB")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="tailor", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="run a prompt through the base or an adapter")
    g.add_argument("prompt")
    g.add_argument("--adapter", default="base")
    g.add_argument("--max-tokens", type=int, default=16)
    g.add_argument("--sample", action="store_true", help="sample instead of greedy")
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(fn=_generate)
    t = sub.add_parser("train", help="train one task adapter")
    t.add_argument("--task", default="upper", choices=["upper", "reverse", "drop"])
    t.add_argument("--quick", action="store_true")
    t.set_defaults(fn=_train)
    c = sub.add_parser("check", help="check the gates on the committed report")
    c.add_argument("--rerun", action="store_true", help="also re-measure the shipped adapters here")
    c.set_defaults(fn=_check)
    e = sub.add_parser("experiments", help="run every experiment and rewrite the report (about 15 minutes)")
    e.add_argument("--workers", type=int, default=None)
    e.add_argument("--report-only", action="store_true", help="rebuild the report from experiments.json")
    e.set_defaults(fn=_experiments)
    s = sub.add_parser("serve", help="OpenAI-style API with one model name per adapter")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--window-ms", type=float, default=5.0)
    s.set_defaults(fn=_serve)
    sub.add_parser("info", help="list the base and adapters").set_defaults(fn=_info)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
