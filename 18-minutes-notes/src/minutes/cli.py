"""minutes serve | worker | eval | loadtest | asr | check | transcribe | maintenance"""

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="minutes", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="run the website (with background workers unless MINUTES_WORKERS=0)")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    sub.add_parser("worker", help="run one background worker on its own")
    ev = sub.add_parser("eval", help="measure summary quality")
    ev.add_argument("--meetings", type=int, default=400)
    ev.add_argument("--write", action="store_true")
    ev.add_argument("--check", action="store_true")
    lt = sub.add_parser("loadtest", help="many people recording and uploading at once")
    lt.add_argument("--users", type=int, default=24)
    lt.add_argument("--workers", type=int, default=3)
    lt.add_argument("--database", default=os.environ.get("MINUTES_LOADTEST_DATABASE_URL"))
    lt.add_argument("--write", action="store_true")
    lt.add_argument("--check", action="store_true")
    sub.add_parser("check", help="check the committed reports against the gates")
    tr = sub.add_parser("transcribe", help="transcribe and summarise one audio file with this configuration")
    tr.add_argument("file")
    tr.add_argument("--language")
    asr = sub.add_parser("asr", help="real speech recognition on synthetic speech (needs the whisper extra)")
    asr.add_argument("--scripts", default=str(Path(__file__).resolve().parents[2] / "eval" / "asr"))
    asr.add_argument("--write", action="store_true")
    asr.add_argument("--check", action="store_true")
    sub.add_parser("maintenance", help="delete old counters, sessions and abandoned uploads")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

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
        from .evaluation import failures, run
        from .report import eval_markdown

        result = run(args.meetings)
        md = eval_markdown(result)
        print(md)
        if args.write:
            _save("eval", result, md)
        return 1 if args.check and failures(result) else 0
    if args.cmd == "loadtest":
        from .loadtest import run
        from .report import load_failures, load_markdown

        result = run(users=args.users, database_url=args.database, workers=args.workers)
        md = load_markdown(result)
        print(md)
        if args.write:
            _save("loadtest", result, md)
        return 1 if args.check and load_failures(result) else 0
    if args.cmd == "check":
        from .evaluation import failures
        from .report import load_failures

        bad = failures(json.loads((ARTIFACTS / "eval.json").read_text()))
        bad += load_failures(json.loads((ARTIFACTS / "loadtest.json").read_text()))
        for line in bad:
            print("FAIL", line)
        print("all gates pass" if not bad else f"{len(bad)} gate(s) failed")
        return 1 if bad else 0
    if args.cmd == "transcribe":
        import copy
        import shutil
        import tempfile

        from .config import Settings
        from .jobs import Pipeline, drain
        from .store import Store
        from .summarize.text import clock

        # the same steps as the website (convert, cut into parts, transcribe, summarise) on a throwaway database
        settings = copy.deepcopy(Settings.from_env())
        settings.database_url, settings.data_dir = "sqlite://", Path(tempfile.mkdtemp())
        store = Store(settings)
        pipeline = Pipeline(store)
        store.signup("cli@example.com", "correct horse battery")
        user = store.session(store.login("cli@example.com", "correct horse battery")[0])[0]
        nid = store.create_note(user, "upload", consent=True, language=args.language or "")
        copy_path = settings.data_dir / "incoming.bin"
        shutil.copyfile(args.file, copy_path)
        store.save_upload(user.id, nid, copy_path, copy_path.stat().st_size)
        drain(pipeline)
        note = store.note(user.id, nid)
        if note["status"] != "done":
            print(note.get("error") or note["status"], file=sys.stderr)
            return 1
        for s in note["segments"]:
            print(f"[{clock(s['start'])}] {s['text']}")
        print()
        print(json.dumps(note["summary"], indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "asr":
        from .asrcheck import failures, markdown, run

        result = run(Path(args.scripts))
        md = markdown(result)
        print(md)
        for line in failures(result):
            print("FAIL", line)
        if args.write:
            _save("asr", result, md)
        return 1 if args.check and failures(result) else 0
    if args.cmd == "maintenance":
        from .config import Settings
        from .store import Store

        print(Store(Settings.from_env()).maintenance())
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
