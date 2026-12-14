"""Command line: run the site, the audit, housekeeping and a local demo."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quad", description="Verified student matching")
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="run the website")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    serve.add_argument(
        "--demo-users",
        type=int,
        default=int(os.environ.get("QUAD_DEMO_USERS", "0")),
        help="first create this many demo students (QUAD_DEV=1 or QUAD_DEMO=1)",
    )
    audit = sub.add_parser("audit", help="run the safety audit")
    audit.add_argument("--users", type=int, default=1500)
    audit.add_argument("--rounds", type=int, default=3000)
    audit.add_argument("--database", default=os.environ.get("QUAD_AUDIT_DATABASE_URL"))
    audit.add_argument("--write", action="store_true", help="save artifacts/report.json and report.md")
    audit.add_argument("--check", action="store_true", help="exit 1 if a gate fails")
    sub.add_parser("check", help="check the committed report against the gates")
    sub.add_parser("maintenance", help="delete expired photos, old chats, sessions and codes")
    sub.add_parser("validate", help="check the universities file")
    demo = sub.add_parser("demo", help="create verified demo students at demo.edu (QUAD_DEV=1 or QUAD_DEMO=1)")
    demo.add_argument("--count", type=int, default=12)
    args = parser.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        from .web import create_app

        if args.demo_users > 0:
            # The free Render demo has no lasting disk, so it re-creates its demo students on every start.
            from .config import from_env
            from .core import Quad

            _demo(Quad(from_env()), args.demo_users)
        uvicorn.run(create_app(), host=args.host, port=args.port, proxy_headers=True, forwarded_allow_ips="*")
        return 0
    if args.cmd == "audit":
        from .audit import run
        from .report import failures, markdown, write

        database = args.database
        if database and database.startswith("postgresql://"):
            database = "postgresql+psycopg://" + database[len("postgresql://") :]
        result = run(n_users=args.users, rounds=args.rounds, database_url=database)
        print(markdown(result))
        if args.write:
            write(result, ARTIFACTS)
        if args.check and failures(result):
            return 1
        return 0
    if args.cmd == "check":
        from .report import failures

        result = json.loads((ARTIFACTS / "report.json").read_text(encoding="utf-8"))
        fails = failures(result)
        for f in fails:
            print("FAIL", f)
        print("all gates pass" if not fails else f"{len(fails)} gate(s) failed")
        return 1 if fails else 0
    if args.cmd == "validate":
        from .config import load_universities

        unis = load_universities(os.environ.get("QUAD_UNIVERSITIES"))
        for u in unis:
            print(f"{u.id:8} {u.name:32} {', '.join(u.email_domains):30} card check: {u.require_id_card}")
        return 0
    from .config import from_env
    from .core import Quad

    settings = from_env()
    quad = Quad(settings)
    if args.cmd == "maintenance":
        print(json.dumps(quad.maintenance(), indent=2))
        return 0
    if args.cmd == "demo":
        return _demo(quad, args.count)
    return 2


def _demo(quad, count: int) -> int:
    import random

    from sqlalchemy import update

    from . import clock
    from .core import next_cutoff
    from .db import users

    if not (quad.settings.dev_mode or quad.settings.demo_mode):
        print("demo users are only for QUAD_DEV=1 or QUAD_DEMO=1", file=sys.stderr)
        return 1
    rng = random.Random(1)
    uni = quad.settings.university("demo")
    names = [
        "Aru", "Dana", "Timur", "Alikhan", "Madina", "Nurlan", "Zarina",
        "Daniyar", "Aigerim", "Yerlan", "Saule", "Bekzat", "Amina", "Ruslan",
    ]  # fmt: skip
    password = "demo-password-1"
    for i in range(count):
        email = f"{names[i % len(names)].lower()}{i}@demo.edu"
        try:
            quad.signup(email, password, date(2003 + i % 4, 1 + i % 12, 10), ip=f"demo-{i}")
        except Exception as exc:  # already exists, or limits
            print(email, exc)
            continue
        quad.verify_email(email, quad.mailer.last_code(email) or "")
        with quad.engine.begin() as conn:
            conn.execute(
                update(users)
                .where(users.c.email == email)
                .values(verified_until=next_cutoff(uni, clock.now().date()), dating_confirmed_at=clock.now())
            )
            uid = conn.execute(users.select().where(users.c.email == email)).mappings().first()["id"]
        quad.save_profile(
            uid,
            {
                "display_name": names[i % len(names)],
                "year_of_study": str(1 + i % 4),
                "program": rng.choice(["CS", "Math", "Biology", "Economics"]),
                "interests": ", ".join(rng.sample(["chess", "football", "hiking", "music", "anime", "books"], 3)),
                "courses": ", ".join(rng.sample(["csci 151", "math 161", "phys 161", "csci 231"], 2)),
                "languages": "english, russian",
                "friends_on": "1",
                "study_on": "1",
                "dating_on": "1",
                "gender": "woman" if i % 2 else "man",
                "interested_in": "man" if i % 2 else "woman",
            },
        )
        print(f"{email} / {password}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
