"""zapis: chat, check, experiment, serve."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="zapis", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chat", help="talk to the assistant in the terminal (in-memory, nothing is saved)")
    c.add_argument("--now", help="pretend the time is this, e.g. 2026-12-14T12:00")
    v = sub.add_parser("validate", help="check a business file")
    v.add_argument("path", nargs="?")
    e = sub.add_parser(
        "experiment", help="the benchmark: conversations, double-booking stress, availability, reminders"
    )
    e.add_argument("--write", action="store_true", help="write artifacts/report.json and report.md")
    e.add_argument("--check", action="store_true", help="exit 1 if any gate fails")
    sub.add_parser("check", help="check the committed report against the gates")
    s = sub.add_parser("serve", help="run the web chat, webhooks and admin API")
    s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    if a.cmd == "chat":
        from .config import load
        from .dialog import Dialog
        from .engine import Engine

        d = Dialog(Engine(load()))
        now = datetime.fromisoformat(a.now) if a.now else datetime.now().replace(second=0, microsecond=0)
        print("Type a message (Ctrl-D to quit).")
        for line in sys.stdin:
            if line.strip():
                print(d.handle("cli:1", line.strip(), now) + "\n")
        return 0
    if a.cmd == "validate":
        import json
        from pathlib import Path

        from .config import DEFAULT, validate

        problems = validate(json.loads(Path(a.path or DEFAULT).read_text(encoding="utf-8")))
        print("valid" if not problems else "\n".join(problems))
        return 1 if problems else 0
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
    import uvicorn

    from .service import create_app

    uvicorn.run(create_app(), host="0.0.0.0", port=a.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
