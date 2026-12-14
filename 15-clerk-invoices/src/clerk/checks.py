"""The checks a bookkeeper runs by eye, run on every document: do the lines add up, is the VAT right for its rate,
does subtotal plus VAT make the total, is the Kazakh BIN a real one (check digit), is the due date after the issue
date, has this invoice been seen before. Anything that fails, or any field that could not be read, sends the
document to the review queue instead of straight into the spreadsheet."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

from . import bin as kzbin
from .extract import Invoice

CENT = Decimal("0.01")
KNOWN_RATES = {Decimal(r) for r in (0, 5, 10, 12, 16, 18, 20, 21, 7, 19, 23, 25)}


@dataclass
class Result:
    invoice: Invoice
    flags: list[str] = field(default_factory=list)  # problems in the document itself
    missing: list[str] = field(default_factory=list)  # fields that could not be read
    status: str = "ok"  # ok | review

    def to_dict(self) -> dict:
        return {**self.invoice.to_dict(), "flags": self.flags, "missing": self.missing, "status": self.status}


def _tol(*vals: Decimal | None, n: int = 1) -> Decimal:
    """Allowed rounding difference: a cent per line, at least two cents."""
    return Decimal("0.02") + CENT * n


def check(inv: Invoice, seen: dict[str, str] | None = None) -> Result:
    r = Result(inv)
    if not inv.has_text:
        r.flags.append("no_text")
        r.status = "review"
        return r
    for f in ("vendor", "number", "date", "total", "currency"):
        if getattr(inv, f) in (None, ""):
            r.missing.append(f)
    if not inv.lines:
        r.missing.append("lines")

    lines_sum = sum((ln.amount for ln in inv.lines), Decimal(0))
    n = max(len(inv.lines), 1)
    rate = inv.vat_rate
    vat = inv.vat or Decimal(0)
    if inv.total is not None:
        if inv.vat_included:
            base = inv.subtotal if inv.subtotal is not None else inv.total
            if inv.lines and abs(lines_sum - base) > _tol(n=n):
                r.flags.append("lines_mismatch" if inv.subtotal is not None else "total_mismatch")
            if inv.subtotal is not None and abs(inv.subtotal - inv.total) > _tol():
                r.flags.append("total_mismatch")
            if rate and vat and "total_mismatch" not in r.flags:
                expect = (inv.total * rate / (100 + rate)).quantize(CENT, ROUND_HALF_UP)
                if abs(expect - vat) > _tol():
                    r.flags.append("vat_mismatch")
        else:
            sub = inv.subtotal if inv.subtotal is not None else lines_sum
            if inv.lines and inv.subtotal is not None and abs(lines_sum - inv.subtotal) > _tol(n=n):
                r.flags.append("lines_mismatch")
            if abs(sub + vat - inv.total) > _tol():
                r.flags.append("total_mismatch")
            if rate is not None:
                expect = (sub * rate / 100).quantize(CENT, ROUND_HALF_UP)
                if abs(expect - vat) > _tol():
                    r.flags.append("vat_mismatch")
        if rate is not None and rate not in KNOWN_RATES:
            r.flags.append("unusual_vat_rate")
    if inv.id_kind == "BIN" and inv.vendor_id and not kzbin.valid(inv.vendor_id):
        r.flags.append("bad_tax_id")
    if inv.date and inv.due_date and inv.due_date < inv.date:
        r.flags.append("due_before_issue")
    if seen is not None:
        keys = [f"file:{inv.sha256}"]
        if inv.number and inv.total is not None:
            keys.append(f"doc:{(inv.vendor_id or inv.vendor or '').lower()}|{inv.number}|{inv.total}")
        prior = next((seen[k] for k in keys if k in seen), None)
        if prior:
            r.flags.append("duplicate")
        for k in keys:
            seen.setdefault(k, inv.file)
    if inv.source == "ai":
        r.flags.append("read_by_ai")
    if r.flags or r.missing:
        r.status = "review"
    return r


def check_all(invoices: list[Invoice]) -> list[Result]:
    seen: dict[str, str] = {}
    return [check(inv, seen) for inv in invoices]
