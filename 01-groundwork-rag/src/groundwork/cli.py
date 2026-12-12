"""Command line interface: `groundwork <command>`. Run `groundwork --help` for details."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import textwrap
from pathlib import Path

from . import __version__
from .config import ConfigError, Settings, load_dotenv
from .evals import DEFAULT_THRESHOLDS, GeminiJudge, LexicalJudge, load_golden, run_eval, write_report
from .llm import GeminiClient, LLMError
from .rag import QuestionError
from .service import build_index, build_pipeline
from .tracing import read_traces, summarize


def _print_answer(answer, show_sources: bool) -> None:
    print(textwrap.fill(answer.answer, width=100, replace_whitespace=False) if answer.answer else "")
    if answer.citations:
        print("\nSources:")
        for c in answer.citations:
            print(f"  [{c.number}] {c.location}")
    if answer.invalid_citations:
        print(f"\nWarning: the answer cites sources that were not provided: {answer.invalid_citations}")
    if show_sources:
        print("\nRetrieved passages:")
        for n, hit in enumerate(answer.sources, start=1):
            print(f"  [{n}] {hit.chunk.location()} (score {hit.score:.2f})")
    print(f"\n({answer.model or 'no model call'}, {answer.latency_ms:.0f} ms, trace {answer.trace_id})")


def cmd_index(args, settings: Settings) -> int:
    index = build_index(settings)
    print(f"Indexed {len(index.chunks)} chunks from {len(index.doc_ids)} documents -> {settings.index_path}")
    return 0


def cmd_ask(args, settings: Settings) -> int:
    pipeline = build_pipeline(settings, offline=args.offline)
    answer = pipeline.ask(args.question, top_k=args.top_k)
    if args.json:
        print(json.dumps(answer.to_dict(include_sources=args.sources), indent=2, ensure_ascii=False))
    else:
        _print_answer(answer, args.sources)
    return 0


def cmd_search(args, settings: Settings) -> int:
    pipeline = build_pipeline(settings, offline=True)
    for n, hit in enumerate(pipeline.search(args.query, args.k), start=1):
        snippet = " ".join(hit.chunk.text.split())[:160]
        print(f"{n}. {hit.chunk.location()}  (score {hit.score:.2f})\n   {snippet}…")
    return 0


def cmd_eval(args, settings: Settings) -> int:
    offline = args.offline or not settings.online
    pipeline = build_pipeline(settings, offline=offline)
    cases = load_golden(Path(args.golden))
    if args.judge == "gemini" or (args.judge == "auto" and not offline):
        if not settings.gemini_api_key:
            print("The gemini judge needs GEMINI_API_KEY", file=sys.stderr)
            return 2
        judge = GeminiJudge(GeminiClient(settings.gemini_api_key, settings.gemini_models))
    else:
        judge = LexicalJudge()

    thresholds = dict(DEFAULT_THRESHOLDS)
    if args.thresholds:
        thresholds.update(json.loads(Path(args.thresholds).read_text(encoding="utf-8")))

    def progress(i, total, result):
        mark = "ok " if result.refusal_correct and result.error is None else "!! "
        print(f"  {mark}[{i}/{total}] {result.id}", file=sys.stderr)

    run = run_eval(pipeline, cases, judge, thresholds, progress=progress)
    md_path, json_path = write_report(run, Path(args.out), Path(args.baseline) if args.baseline else None)
    print(f"\n{'PASSED' if run.passed else 'FAILED'}  ({run.generator}, judge: {run.judge})")
    for name, value in run.metrics.items():
        if name not in ("cases", "errors"):
            print(f"  {name:<20} {value}")
    for failure in run.failures:
        print(f"  threshold failed: {failure}")
    print(f"\nReport: {md_path}\nJSON:   {json_path}")
    return 0 if run.passed else 1


def cmd_traces(args, settings: Settings) -> int:
    print(json.dumps(summarize(read_traces(settings.traces_path, last=args.last)), indent=2))
    return 0


def cmd_serve(args, settings: Settings) -> int:
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level="info")
    return 0


def cmd_mcp(args, settings: Settings) -> int:
    from .mcp_server import build_mcp_server

    # Logs go to stderr: on stdio transport, stdout belongs to the MCP protocol.
    server = build_mcp_server(build_pipeline(settings, offline=args.offline))
    server.run(transport=args.transport)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="groundwork", description="Cited answers from your own documents, with evals built in."
    )
    parser.add_argument("--version", action="version", version=f"groundwork {__version__}")
    parser.add_argument("--docs", help="documents folder (default: $GROUNDWORK_DOCS or data/docs)")
    parser.add_argument("--index", help="index file (default: $GROUNDWORK_INDEX)")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("index", help="build the search index from the documents folder")

    p = sub.add_parser("ask", help="ask a question and get a cited answer")
    p.add_argument("question")
    p.add_argument("-k", "--top-k", type=int, default=None)
    p.add_argument("--sources", action="store_true", help="also show every retrieved passage")
    p.add_argument("--json", action="store_true", help="print the full answer as JSON")
    p.add_argument("--offline", action="store_true", help="never call Gemini")

    p = sub.add_parser("search", help="show the passages retrieval finds for a query")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5)

    p = sub.add_parser("eval", help="run the golden set and write a report; exits 1 below thresholds")
    p.add_argument("--golden", default="evals/golden.jsonl")
    p.add_argument("--out", default="reports")
    p.add_argument("--baseline", help="earlier eval-report.json to compare against")
    p.add_argument("--thresholds", help="JSON file overriding metric thresholds")
    p.add_argument("--judge", choices=["auto", "gemini", "lexical"], default="auto")
    p.add_argument("--offline", action="store_true", help="extractive answers, lexical judge")

    p = sub.add_parser("traces", help="summarise recorded traces: latency, refusals, errors, tokens")
    p.add_argument("--last", type=int, default=None)

    p = sub.add_parser("serve", help="run the REST API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    p = sub.add_parser("mcp", help="run the MCP server")
    p.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    p.add_argument("--offline", action="store_true")
    return parser


COMMANDS = {
    "index": cmd_index,
    "ask": cmd_ask,
    "search": cmd_search,
    "eval": cmd_eval,
    "traces": cmd_traces,
    "serve": cmd_serve,
    "mcp": cmd_mcp,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    load_dotenv()
    try:
        settings = Settings.from_env()
        overrides = {}
        if args.docs:
            overrides["docs_dir"] = Path(args.docs)
        if args.index:
            overrides["index_path"] = Path(args.index)
        if overrides:
            settings = Settings(**{**settings.__dict__, **overrides})
        return COMMANDS[args.command](args, settings)
    except (ConfigError, QuestionError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except LLMError as exc:
        print(f"model error: {exc}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
