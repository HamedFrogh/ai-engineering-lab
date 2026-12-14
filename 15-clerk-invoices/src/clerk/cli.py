"""clerk: read, corpus, experiment, check, serve."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="clerk", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read", help="read and check PDFs, print a summary, optionally write a file")
    r.add_argument("paths", nargs="+", help="PDF files or folders")
    r.add_argument("--out", help="write here; the format follows the name: .xlsx, .csv, xero.csv, quickbooks.csv")
    sub.add_parser("corpus", help="rebuild the benchmark corpus (needs the dev extras and a DejaVu font)")
    e = sub.add_parser("experiment", help="the benchmark on the committed corpus")
    e.add_argument("--write", action="store_true", help="write artifacts/report.json and report.md")
    e.add_argument("--check", action="store_true", help="exit 1 if any gate fails")
    sub.add_parser("check", help="check the committed report against the gates")
    s = sub.add_parser("serve", help="run the web page and API")
    s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    if a.cmd == "read":
        from . import export
        from .pipeline import process

        paths = []
        for p in map(Path, a.paths):
            paths += sorted(p.rglob("*.pdf")) if p.is_dir() else [p]
        results = process([(str(p), p.read_bytes()) for p in paths])
        for res in results:
            inv = res.invoice
            why = ", ".join(res.flags + [f"missing {m}" for m in res.missing])
            print(
                f"{res.status:6}  {inv.file}  {inv.vendor or '?'}  {inv.number or '?'}  "
                f"{inv.total if inv.total is not None else '?'} {inv.currency or ''}  {why}"
            )
        if a.out:
            name = a.out.lower()
            fmt = (
                "xlsx"
                if name.endswith(".xlsx")
                else "xero"
                if "xero" in name
                else "quickbooks"
                if "quickbooks" in name
                else "lines_csv"
                if "lines" in name
                else "csv"
            )
            Path(a.out).write_bytes(export.render(fmt, results))
            print(f"wrote {a.out}")
        return 0
    if a.cmd == "corpus":
        from .corpus import build

        print(f"{len(build())} documents written")
        return 0
    if a.cmd in ("experiment", "check"):
        from . import report

        if a.cmd == "experiment":
            from .experiment import run

            res = run()
            if a.write:
                report.write(res)
        else:
            res = report.load()
        print(report.markdown(res))
        failed = [k for k, ok in report.gates(res).items() if not ok]
        if failed and (a.cmd == "check" or a.check):
            print("FAILED: " + "; ".join(failed))
            return 1
        return 0
    if a.cmd == "serve":
        from .service import main as serve

        serve(a.port)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
