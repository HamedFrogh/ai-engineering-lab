"""The benchmark: read every PDF in the corpus, run the checks, and score against the ground truth.

- field accuracy: share of fields read exactly right, on documents that have a text layer; reported per layout,
  with the held-out layout (never used while building the parser) reported apart
- flag recall: share of planted problems that end up flagged
- false alarms: share of clean documents sent to review
- scans: every PDF without a text layer must go to review
- silent errors: documents passed as ok whose total, VAT or vendor id is wrong (the expensive kind of mistake)
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path

from .checks import check, check_all
from .corpus import ROOT
from .extract import Invoice, parse_text, read
from .unseen import UNSEEN

FIELDS = ["vendor", "vendor_id", "number", "date", "due_date", "currency", "vat_rate", "vat", "total", "lines"]
HELD_OUT = "held_out_bill"


def _norm(field: str, v):
    if v is None or v == "":
        return None
    if field in ("vat", "total", "vat_rate"):
        return Decimal(str(v)).normalize()
    if field in ("date", "due_date"):
        return v if isinstance(v, str) else v.isoformat()
    if field == "vendor":
        return " ".join(str(v).replace("«", "").replace("»", "").replace('"', "").lower().split())
    return str(v)


def _lines_ok(got, want) -> bool:
    if len(got) != len(want):
        return False
    for g, w in zip(got, want, strict=True):
        if Decimal(str(g.amount)) != Decimal(w["amount"]) or Decimal(str(g.qty)) != Decimal(w["qty"]):
            return False
        if g.description.strip() != w["description"]:
            return False
    return True


def run(root: Path = ROOT) -> dict:
    truth = json.loads((root / "truth.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    invoices = [read((root / d["file"]).read_bytes(), d["file"]) for d in truth]
    results = check_all(invoices)
    secs = time.perf_counter() - t0

    per_layout: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    per_field: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    misses: list[dict] = []
    planted = caught = clean = false_alarm = scans = scans_review = silent = 0
    for d, r in zip(truth, results, strict=True):
        inv = r.invoice
        problems = d["problems"]
        if "no_text" in problems:
            scans += 1
            scans_review += r.status == "review"
            continue
        group = "held_out" if d["kind"] == HELD_OUT else "dev"
        for f in FIELDS:
            ok = _lines_ok(inv.lines, d["lines"]) if f == "lines" else _norm(f, getattr(inv, f)) == _norm(f, d[f])
            per_layout[d["kind"]][0] += ok
            per_layout[d["kind"]][1] += 1
            per_field[f"{group}:{f}"][0] += ok
            per_field[f"{group}:{f}"][1] += 1
            if not ok and len(misses) < 40:
                misses.append(
                    {
                        "file": d["file"],
                        "field": f,
                        "got": str(getattr(inv, f) if f != "lines" else len(inv.lines)),
                        "want": str(d[f] if f != "lines" else len(d["lines"])),
                    }
                )
        for p in problems:
            planted += 1
            caught += p in r.flags
        if not problems:
            clean += 1
            false_alarm += r.status == "review"
        if r.status == "ok" and (
            _norm("total", inv.total) != _norm("total", d["total"])
            or _norm("vat", inv.vat) != _norm("vat", d["vat"])
            or _norm("vendor_id", inv.vendor_id) != _norm("vendor_id", d["vendor_id"])
        ):
            silent += 1

    def acc(group: str) -> float:
        hit = sum(v[0] for k, v in per_field.items() if k.startswith(group + ":"))
        tot = sum(v[1] for k, v in per_field.items() if k.startswith(group + ":"))
        return round(hit / tot, 4) if tot else 0.0

    unseen = run_unseen()
    by_kind = defaultdict(int)
    for d in truth:
        by_kind[d["kind"] if "no_text" not in d["problems"] else "scan"] += 1
    return {
        "documents": len(truth),
        "documents_by_layout": dict(by_kind),
        "field_accuracy": {"dev_layouts": acc("dev"), "held_out_layout": acc("held_out")},
        "field_accuracy_by_layout": {k: round(v[0] / v[1], 4) for k, v in sorted(per_layout.items())},
        "field_accuracy_by_field": {k: round(v[0] / v[1], 4) for k, v in sorted(per_field.items())},
        "problems": {"planted": planted, "flagged": caught, "recall": round(caught / planted, 4) if planted else 1.0},
        "clean_documents": {
            "count": clean,
            "sent_to_review": false_alarm,
            "false_review_rate": round(false_alarm / clean, 4) if clean else 0.0,
        },
        "scans": {"count": scans, "sent_to_review": scans_review},
        "silent_errors": silent,
        "unseen_hand_typed": unseen,
        "seconds_per_document": round(secs / len(truth), 4),
        "examples_of_misses": misses,
        "as_of": date.today().isoformat(),
    }


def run_unseen() -> dict:
    """The hand-typed set: field accuracy, and how many went through as ok with a wrong total or VAT."""
    hit = tot = ok_docs = silent = 0
    for k, case in enumerate(UNSEEN):
        inv = Invoice(file=f"unseen-{k}", sha256=f"unseen-{k}")
        parse_text(case["text"], inv)
        r = check(inv)
        want = case["want"]
        for f, w in want.items():
            g = getattr(inv, f)
            if f == "lines":
                good = len(g) == w
            elif f in ("total", "vat"):
                good = g is not None and Decimal(str(g)) == Decimal(w)
            elif f in ("date", "due_date"):
                good = g is not None and g.isoformat() == w
            else:
                good = (g or None) == w
            hit += good
            tot += 1
        if r.status == "ok":
            ok_docs += 1
            wrong = any(
                f in want and (getattr(inv, f) is None or Decimal(str(getattr(inv, f))) != Decimal(want[f]))
                for f in ("total", "vat")
            )
            silent += wrong
    return {
        "documents": len(UNSEEN),
        "field_accuracy": round(hit / tot, 4),
        "passed_as_ok": ok_docs,
        "passed_as_ok_with_wrong_total_or_vat": silent,
    }
