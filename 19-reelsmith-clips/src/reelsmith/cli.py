"""reelsmith serve | worker | eval | loadtest | speech | make-sample | check | maintenance"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"


def _save(name: str, result: dict, md: str) -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    (ARTIFACTS / f"{name}.md").write_text(md)


def _whisper():
    from .speech import Whisper

    return Whisper(os.environ.get("WHISPER_MODEL", "base"), os.environ.get("WHISPER_COMPUTE", "int8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="reelsmith", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="run the website (with background workers unless REELSMITH_WORKERS=0)")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    sub.add_parser("worker", help="run one background worker on its own")
    ev = sub.add_parser("eval", help="clip picking benchmark on generated talks with known highlights")
    ev.add_argument("--talks", type=int, default=200)
    ev.add_argument("--write", action="store_true")
    ev.add_argument("--check", action="store_true")
    lt = sub.add_parser("loadtest", help="many people uploading at once, with workers and one dying worker")
    lt.add_argument("--users", type=int, default=16)
    lt.add_argument("--workers", type=int, default=3)
    lt.add_argument("--database", default=os.environ.get("REELSMITH_LOADTEST_DATABASE_URL"))
    lt.add_argument("--write", action="store_true")
    lt.add_argument("--check", action="store_true")
    sp = sub.add_parser("speech", help="real speech recognition on spoken talks (needs the whisper extra)")
    sp.add_argument("--talks", type=int, default=3)
    sp.add_argument("--write", action="store_true")
    sp.add_argument("--check", action="store_true")
    ms = sub.add_parser("make-sample", help="build the site's demo video")
    ms.add_argument("out", nargs="?", default="sample")
    ms.add_argument("--whisper", action="store_true", help="take the words from real speech recognition")
    sub.add_parser("check", help="check the committed reports against their gates")
    sub.add_parser("maintenance", help="delete old sessions, counters, videos and renders")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)

    if args.cmd == "serve":
        import uvicorn

        from .web import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port, proxy_headers=True, forwarded_allow_ips="*")
        return 0
    if args.cmd == "worker":
        from .config import Settings
        from .jobs import Pipeline, Worker
        from .store import Store

        worker = Worker(Pipeline(Store(Settings.from_env())))
        with contextlib.suppress(KeyboardInterrupt):
            worker.run()
        return 0
    if args.cmd == "eval":
        from .evaluation import failures, markdown, run

        result = run(args.talks)
        md = markdown(result)
        print(md)
        if args.write:
            _save("eval", result, md)
        return 1 if args.check and failures(result) else 0
    if args.cmd == "loadtest":
        from .loadtest import failures, markdown, run

        result = run(users=args.users, workers=args.workers, database_url=args.database)
        md = markdown(result)
        print(md)
        if args.write:
            _save("loadtest", result, md)
        return 1 if args.check and failures(result) else 0
    if args.cmd == "speech":
        from .sample import speech_check, speech_failures, speech_markdown

        result = speech_check(_whisper(), talks=args.talks)
        md = speech_markdown(result)
        print(md)
        if args.write:
            _save("speech", result, md)
        return 1 if args.check and speech_failures(result) else 0
    if args.cmd == "make-sample":
        from .sample import make_sample

        print(json.dumps(make_sample(Path(args.out), _whisper() if args.whisper else None), indent=2))
        return 0
    if args.cmd == "check":
        from .evaluation import failures as eval_failures
        from .loadtest import failures as load_failures

        bad = eval_failures(json.loads((ARTIFACTS / "eval.json").read_text()))
        bad += load_failures(json.loads((ARTIFACTS / "loadtest.json").read_text()))
        if (ARTIFACTS / "speech.json").exists():
            from .sample import speech_failures

            bad += speech_failures(json.loads((ARTIFACTS / "speech.json").read_text()))
        for line in bad:
            print("FAIL", line)
        print("all gates pass" if not bad else f"{len(bad)} gate(s) failed")
        return 1 if bad else 0
    if args.cmd == "maintenance":
        from .config import Settings
        from .store import Store

        print(Store(Settings.from_env()).maintenance())
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
