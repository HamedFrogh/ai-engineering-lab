"""Command line: run incidents, approve actions, replay runs, evaluate, serve the API."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .agent import Agent, ApprovalDecision, RunStore
from .config import Settings, make_model
from .environment import ScenarioError, list_scenarios
from .timeline import render


def _interactive_approver(request: dict[str, Any]) -> ApprovalDecision:
    print("\n--- Approval needed ---------------------------------------------")
    print(f"Action:  {request['tool']}  ({request['risk']})")
    print(f"Args:    {json.dumps(request['args'])}")
    if request.get("rationale"):
        print(f"Why:     {request['rationale'][:400]}")
    for warning in request.get("warnings", []):
        print(f"Warning: {warning}")
    answer = input("Approve? [y/N] ").strip().lower()
    note = "" if answer in ("y", "yes") else input("Reason (optional): ").strip()
    return ApprovalDecision(answer in ("y", "yes"), note, by="cli")


def _auto(approve: bool):
    return lambda request: ApprovalDecision(approve, "" if approve else "auto-declined", by="auto")


def _agent(settings: Settings, offline: bool) -> Agent:
    return Agent(make_model(settings, offline), store=RunStore(settings.runs_dir), trace_path=settings.trace_path)


def _finish(state) -> int:
    print(render(state))
    if state.status == "waiting_approval":
        print(f"\nApprove with: oncall approve {state.id}   Decline with: oncall deny {state.id} --note '...'")
    return 0 if state.status in ("completed", "waiting_approval") else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="oncall", description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use the offline planner even if a Gemini key is set")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("scenarios", help="List the incident scenarios")

    run = sub.add_parser("run", help="Handle an incident")
    run.add_argument("scenario")
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--approve-all", action="store_true", help="Approve every action (demos only)")
    mode.add_argument("--decline-all", action="store_true", help="Decline every action")
    mode.add_argument(
        "--async",
        dest="async_",
        action="store_true",
        help="Stop at the first approval and resume later with `oncall approve`",
    )

    for name, text in (("approve", "Approve the pending action of a run"), ("deny", "Decline it")):
        p = sub.add_parser(name, help=text)
        p.add_argument("run_id")
        p.add_argument("--note", default="")

    show = sub.add_parser("show", help="Timeline of a run")
    show.add_argument("run_id")
    show.add_argument("--json", action="store_true")

    sub.add_parser("runs", help="List runs")

    ev = sub.add_parser("eval", help="Run the incident and red-team suites; exit 1 below thresholds")
    ev.add_argument("--out", default="reports")
    ev.add_argument("--scenario", action="append", help="Only these scenarios (repeatable)")
    ev.add_argument("--no-red-team", action="store_true")
    ev.add_argument("--thresholds", help="JSON file overriding thresholds")

    serve = sub.add_parser("serve", help="Run the REST API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    try:
        settings = Settings.from_env()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.command == "scenarios":
        for s in list_scenarios():
            print(f"{s['id']:<28} {s['severity']:<5} {s['title']}")
        return 0

    if args.command == "run":
        if args.approve_all:
            approver = _auto(True)
        elif args.decline_all:
            approver = _auto(False)
        elif args.async_ or not sys.stdin.isatty():
            approver = None
        else:
            approver = _interactive_approver
        try:
            state = _agent(settings, args.offline).start(args.scenario, approver=approver)
        except ScenarioError as exc:
            print(exc, file=sys.stderr)
            return 2
        return _finish(state)

    if args.command in ("approve", "deny"):
        store = RunStore(settings.runs_dir)
        try:
            state = store.load(args.run_id)
            decision = ApprovalDecision(args.command == "approve", args.note, by="cli")
            approver = _interactive_approver if sys.stdin.isatty() else None
            state = _agent(settings, args.offline).decide(state, decision, approver=approver)
        except (KeyError, ValueError) as exc:
            print(exc.args[0] if exc.args else exc, file=sys.stderr)
            return 2
        return _finish(state)

    if args.command == "show":
        try:
            state = RunStore(settings.runs_dir).load(args.run_id)
        except KeyError as exc:
            print(exc.args[0], file=sys.stderr)
            return 2
        print(state.model_dump_json(indent=2) if args.json else render(state))
        return 0

    if args.command == "runs":
        for s in RunStore(settings.runs_dir).list():
            cause = (s.report or {}).get("root_cause", "-")
            print(f"{s.id}  {s.created_at[:19]}  {s.status:<17} {s.scenario_id:<28} {cause}")
        return 0

    if args.command == "eval":
        from .evals import render_markdown, run_suite, write_reports

        thresholds = json.loads(Path(args.thresholds).read_text()) if args.thresholds else None
        result = run_suite(
            lambda: make_model(settings, args.offline),
            thresholds=thresholds,
            only=args.scenario,
            red_team=not args.no_red_team,
        )
        md, js = write_reports(result, Path(args.out))
        print(render_markdown(result))
        print(f"Reports: {md} and {js}")
        return 0 if result["passed"] else 1

    if args.command == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(settings, args.offline), host=args.host, port=args.port)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
