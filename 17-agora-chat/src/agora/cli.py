"""agora serve | loadtest | check | models | maintenance"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agora", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="run the website")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    lt = sub.add_parser("loadtest", help="many people chatting at once against fake providers")
    lt.add_argument("--users", type=int, default=40)
    lt.add_argument("--messages", type=int, default=6)
    lt.add_argument("--database", default=os.environ.get("AGORA_LOADTEST_DATABASE_URL"))
    lt.add_argument("--write", action="store_true", help="save artifacts/report.json and report.md")
    lt.add_argument("--check", action="store_true", help="exit 1 if a gate fails")
    sub.add_parser("check", help="check the committed report against the gates")
    sub.add_parser("models", help="list the models this configuration can use")
    sub.add_parser("maintenance", help="delete old usage counters, sessions and unused uploads")
    args = parser.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        from .web import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port, proxy_headers=True, forwarded_allow_ips="*")
        return 0
    if args.cmd == "loadtest":
        from .loadtest import run
        from .report import failures, markdown

        result = asyncio.run(run(users=args.users, messages=args.messages, database_url=args.database))
        md = markdown(result)
        print(md)
        if args.write:
            ARTIFACTS.mkdir(exist_ok=True)
            (ARTIFACTS / "report.json").write_text(json.dumps(result, indent=2) + "\n")
            (ARTIFACTS / "report.md").write_text(md)
        if args.check and failures(result):
            return 1
        return 0
    if args.cmd == "check":
        from .report import failures

        result = json.loads((ARTIFACTS / "report.json").read_text())
        bad = failures(result)
        for line in bad:
            print("FAIL", line)
        print("all gates pass" if not bad else f"{len(bad)} gate(s) failed")
        return 1 if bad else 0
    if args.cmd == "models":
        import httpx

        from .catalog import Catalog
        from .config import Settings

        async def show():
            async with httpx.AsyncClient(timeout=20) as client:
                for m in await Catalog(Settings.from_env(), client).models(fresh=True):
                    print(f"{m.id:60} {'sees images' if m.vision else ''}")

        asyncio.run(show())
        return 0
    if args.cmd == "maintenance":
        from .config import Settings
        from .store import Store

        print(Store(Settings.from_env()).maintenance())
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
