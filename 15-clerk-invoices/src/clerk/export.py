"""Writes the results out: a spreadsheet (documents, line items, review queue), plain CSV, and bills CSVs shaped
for Xero and QuickBooks Online imports. The Xero and QuickBooks column layouts follow their published import
templates but have not been tried in a real import; the account code and tax type are placeholders to set per
client."""

from __future__ import annotations

import csv
import io

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from .checks import Result

DOC_COLS = [
    "file",
    "status",
    "flags",
    "missing",
    "vendor",
    "vendor_id",
    "number",
    "date",
    "due_date",
    "currency",
    "subtotal",
    "vat_rate",
    "vat",
    "total",
    "lines",
]
LINE_COLS = ["file", "vendor", "number", "date", "currency", "description", "qty", "unit_price", "amount"]
REASONS = {
    "no_text": "No text layer (scan or photo): needs AI reading or typing in",
    "total_mismatch": "Subtotal and VAT don't add up to the total",
    "vat_mismatch": "VAT amount doesn't match its rate",
    "lines_mismatch": "Line items don't add up to the subtotal",
    "bad_tax_id": "The BIN fails its check digit (mistyped or fake)",
    "due_before_issue": "Due date is before the issue date",
    "duplicate": "Same invoice already in this batch",
    "unusual_vat_rate": "VAT rate is not a usual one",
    "read_by_ai": "Read by AI: check the numbers against the document",
}


def _num(v):
    if v in (None, ""):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return int(f) if f.is_integer() and "." not in str(v) else f


def doc_rows(results: list[Result]) -> list[dict]:
    rows = []
    for r in results:
        d = r.to_dict()
        rows.append(
            {
                **{k: d.get(k) for k in DOC_COLS},
                "flags": ", ".join(r.flags),
                "missing": ", ".join(r.missing),
                "lines": len(r.invoice.lines),
            }
        )
    return rows


def line_rows(results: list[Result]) -> list[dict]:
    rows = []
    for r in results:
        inv = r.invoice
        for ln in inv.lines:
            rows.append(
                {
                    "file": inv.file,
                    "vendor": inv.vendor,
                    "number": inv.number,
                    "date": inv.date.isoformat() if inv.date else None,
                    "currency": inv.currency,
                    "description": ln.description,
                    "qty": str(ln.qty),
                    "unit_price": str(ln.unit_price) if ln.unit_price is not None else None,
                    "amount": str(ln.amount),
                }
            )
    return rows


def to_csv(rows: list[dict], cols: list[str]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return ("﻿" + buf.getvalue()).encode("utf-8")  # the BOM makes Excel open Cyrillic correctly


def to_xlsx(results: list[Result]) -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Documents"
    _sheet(ws, DOC_COLS, doc_rows(results), money={"subtotal", "vat", "total", "vat_rate"})
    review = [r for r in results if r.status == "review"]
    _sheet(wb.create_sheet("Lines"), LINE_COLS, line_rows(results), money={"qty", "unit_price", "amount"})
    rs = wb.create_sheet("Review")
    rows = [
        {
            "file": r.invoice.file,
            "vendor": r.invoice.vendor,
            "number": r.invoice.number,
            "total": r.to_dict()["total"],
            "why": "; ".join([REASONS.get(f, f) for f in r.flags] + [f"Could not read: {m}" for m in r.missing]),
        }
        for r in review
    ]
    _sheet(rs, ["file", "vendor", "number", "total", "why"], rows, money={"total"})
    bad = PatternFill("solid", fgColor="FDE2E1")
    for row in ws.iter_rows(min_row=2):
        if row[1].value == "review":
            for c in row:
                c.fill = bad
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def _sheet(ws, cols: list[str], rows: list[dict], money: set[str]) -> None:
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True)
    for row in rows:
        ws.append([_num(row.get(k)) if k in money else row.get(k) for k in cols])
    for i, col in enumerate(cols, 1):
        width = max([len(str(col))] + [len(str(r.get(col) or "")) for r in rows[:200]])
        ws.column_dimensions[get_column_letter(i)].width = min(max(10, width + 2), 50)
    ws.freeze_panes = "A2"


def to_xero(results: list[Result], account: str = "429", tax_type: str = "Tax on Purchases") -> bytes:
    """Xero 'Import bills' CSV. Only documents that passed the checks."""
    cols = [
        "*ContactName",
        "*InvoiceNumber",
        "*InvoiceDate",
        "*DueDate",
        "Description",
        "*Quantity",
        "*UnitAmount",
        "*AccountCode",
        "*TaxType",
        "Currency",
    ]
    rows = []
    for r in results:
        inv = r.invoice
        if r.status != "ok":
            continue
        for ln in inv.lines:
            rows.append(
                {
                    "*ContactName": inv.vendor,
                    "*InvoiceNumber": inv.number,
                    "*InvoiceDate": inv.date.strftime("%d/%m/%Y") if inv.date else "",
                    "*DueDate": (inv.due_date or inv.date).strftime("%d/%m/%Y") if inv.date else "",
                    "Description": ln.description,
                    "*Quantity": str(ln.qty),
                    "*UnitAmount": str(ln.unit_price if ln.unit_price is not None else ln.amount),
                    "*AccountCode": account,
                    "*TaxType": tax_type,
                    "Currency": inv.currency,
                }
            )
    return to_csv(rows, cols)


def to_quickbooks(results: list[Result], account: str = "Office Expenses") -> bytes:
    """QuickBooks Online bills import CSV. Only documents that passed the checks."""
    cols = ["Bill No", "Supplier", "Bill Date", "Due Date", "Account", "Line Description", "Line Amount", "Currency"]
    rows = []
    for r in results:
        inv = r.invoice
        if r.status != "ok":
            continue
        for ln in inv.lines:
            rows.append(
                {
                    "Bill No": inv.number,
                    "Supplier": inv.vendor,
                    "Bill Date": inv.date.strftime("%m/%d/%Y") if inv.date else "",
                    "Due Date": (inv.due_date or inv.date).strftime("%m/%d/%Y") if inv.date else "",
                    "Account": account,
                    "Line Description": ln.description,
                    "Line Amount": str(ln.amount),
                    "Currency": inv.currency,
                }
            )
    return to_csv(rows, cols)


FORMATS = {
    "xlsx": ("clerk.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    "csv": ("clerk-documents.csv", "text/csv"),
    "lines_csv": ("clerk-lines.csv", "text/csv"),
    "xero": ("xero-bills.csv", "text/csv"),
    "quickbooks": ("quickbooks-bills.csv", "text/csv"),
}


def render(fmt: str, results: list[Result]) -> bytes:
    if fmt == "xlsx":
        return to_xlsx(results)
    if fmt == "csv":
        return to_csv(doc_rows(results), DOC_COLS)
    if fmt == "lines_csv":
        return to_csv(line_rows(results), LINE_COLS)
    if fmt == "xero":
        return to_xero(results)
    if fmt == "quickbooks":
        return to_quickbooks(results)
    raise ValueError(fmt)
