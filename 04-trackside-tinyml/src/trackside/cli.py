"""Command line: ``trackside build | demo | info``."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import cbuild, pipeline, quant
from .signals import FS, Event, make_stream
from .stream import debounce, smoothed_timeline, windows


def cmd_build(args: argparse.Namespace) -> int:
    cfg = pipeline.BuildConfig()
    if args.quick:
        cfg = pipeline.BuildConfig(
            train_per_class=300, val_per_class=100, calib_per_class=50, test_per_class=150, streams=5, stream_seconds=90
        )
        cfg.train.epochs = 8
        cfg.train.batch_size = 32
    report = pipeline.run(cfg, Path(args.out), log=print if args.verbose else lambda *_: None)
    print((Path(args.out) / "report.md").read_text())
    failed = [k for k, g in report["gates"].items() if not g["passed"]]
    if args.ship and not failed:
        pipeline.ship(Path(args.out))
        print("shipped: artifacts/ and c/model/ updated")
    if failed and not args.quick:
        print("FAILED gates: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


def _demo_events() -> list[Event]:
    return [
        Event("vehicle", 8.0, 11.0),
        Event("train", 20.0, 31.0),
        Event("work", 42.0, 46.0),
        Event("train", 55.0, 63.0),
    ]


def cmd_demo(args: argparse.Namespace) -> int:
    q = quant.load(pipeline.ARTIFACTS / "model_int8.npz")
    stream, truth = make_stream(args.seconds, args.seed, events=_demo_events() if args.seconds >= 70 else None)
    wins, t_end = windows(stream)
    engine = "Python int8 reference"
    preds = q.predict(wins)
    if cbuild.compiler() and not args.python:
        with tempfile.TemporaryDirectory() as tmp:
            binary = cbuild.build(pipeline.C_DIR, pipeline.MODEL_DIR, Path(tmp) / "trackside_host")
            preds, _ = cbuild.run(binary, wins)
        engine = "C engine (compiled for this machine)"
    print(f"{args.seconds} s recording, {len(wins)} windows every {1000 // 4} ms, classified by the {engine}\n")
    print("ground truth:")
    for ev in truth:
        print(f"  {ev.start_s:6.1f} - {ev.end_s:6.1f} s  {ev.label}")
    print("\nwhat the sensor saw (majority of the last 4 windows):")
    for a, b, label in smoothed_timeline(np.asarray(preds), t_end):
        if b - a >= 0.5:
            print(f"  {a:6.1f} - {b:6.1f} s  {label}")
    print("\ntrain alarms (3 of 4 windows to raise, 1 s of quiet to clear):")
    for d in debounce(np.asarray(preds), t_end):
        print(f"  raised {d.start_s:6.1f} s, cleared {d.end_s:6.1f} s")
    return 0


def cmd_info(_: argparse.Namespace) -> int:
    q = quant.load(pipeline.ARTIFACTS / "model_int8.npz")
    print(f"sample rate          {FS} Hz, window 1 s, 3 axes, int16 counts")
    print(f"multiply-accumulates {quant.macs():,} per inference")
    print(f"flash                {q.flash_bytes():,} bytes")
    print(f"RAM                  {quant.arena_bytes():,} bytes (static arena)")
    print(f"input multiplier     {q.in_mult} * 2^{q.in_shift}")
    print(f"activation scales    {q.act_scales}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trackside", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="train, quantize, export C, check parity and events, write a report")
    b.add_argument("--out", default="reports")
    b.add_argument("--ship", action="store_true", help="copy a passing build into artifacts/ and c/model/")
    b.add_argument("--quick", action="store_true", help="small, fast build for smoke tests (gates not enforced)")
    b.add_argument("-v", "--verbose", action="store_true")
    b.set_defaults(func=cmd_build)
    d = sub.add_parser("demo", help="run the shipped model over a simulated recording")
    d.add_argument("--seconds", type=int, default=75)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--python", action="store_true", help="use the Python int8 reference instead of the C engine")
    d.set_defaults(func=cmd_demo)
    i = sub.add_parser("info", help="print the shipped model's memory and compute budget")
    i.set_defaults(func=cmd_info)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
