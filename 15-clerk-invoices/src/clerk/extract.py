"""Reads an invoice or receipt PDF into fields, without AI: the PDF's own text layer, read with its layout kept,
and label words in Russian, Kazakh and English. A PDF with no text layer (a scan or a phone photo) is marked
for review, or handed to the optional AI reader (see llm.py)."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from decimal import Decimal

from pypdf import PdfReader

from .numbers import AMOUNT_RE, parse_date, to_decimal

TOTAL = [
    "всего к оплате",
    "итого к оплате",
    "төлеуге барлығы",
    "amount due",
    "balance due",
    "total due",
    "grand total",
    "total amount",
    "total",
]
SUBTOTAL = ["итого без ндс", "сумма без ндс", "net amount", "net total", "subtotal", "sub-total", "итого", "барлығы"]
VAT = [
    "в том числе ндс",
    "в т.ч. ндс",
    "оның ішінде ққс",
    "incl. vat",
    "including vat",
    "ндс",
    "ққс",
    "vat",
    "tax",
    "gst",
    "sales tax",
]
NO_VAT = ["без ндс", "ққс-сыз", "ққс салынбайды", "vat exempt", "no vat"]
DUE = ["оплатить до", "срок оплаты", "төлеу мерзімі", "payment due", "due date", "due by", "due"]
ISSUED = ["invoice date", "date of issue", "issue date", "issued", "date"]
VENDOR = ["поставщик", "жеткізуші", "продавец", "сатушы", "from", "supplier", "vendor", "seller"]
TAX_ID = re.compile(
    r"(БИН/ИИН|БИН|ИИН|БСН/ЖСН|БСН|ЖСН|ИНН|VAT No\.?|VAT ID|Tax ID|BIN)\s*:?\s*([A-Z]{2}\d{8,12}|\d{9,12})"
)
NUMBER = re.compile(r"(?:Invoice\s*(?:No\.?|Number|#)|№|#)\s*:?\s*([A-Za-z0-9][\w\-/]*)", re.I)
TABLE_HEAD = re.compile(r"(наименование|атауы|товары|description|item|кол-во|саны|qty)", re.I)
CURRENCY = {
    "KZT": ["kzt", "₸", "тенге", "теңге", "тг"],
    "USD": ["usd", "$"],
    "EUR": ["eur", "€"],
    "RUB": ["rub", "₽", "руб"],
}
KZ_ID = {"БИН/ИИН", "БИН", "ИИН", "БСН/ЖСН", "БСН", "ЖСН", "BIN"}
CELL = re.compile(r"\S+(?: \S+)*")  # cells are separated by two or more spaces


@dataclass
class Line:
    description: str
    qty: Decimal
    unit_price: Decimal | None
    amount: Decimal


@dataclass
class Invoice:
    file: str
    sha256: str
    has_text: bool = True
    vendor: str | None = None
    vendor_id: str | None = None
    id_kind: str | None = None
    number: str | None = None
    date: date | None = None
    due_date: date | None = None
    currency: str | None = None
    subtotal: Decimal | None = None
    vat: Decimal | None = None
    vat_rate: Decimal | None = None
    vat_included: bool | None = None
    total: Decimal | None = None
    lines: list[Line] = field(default_factory=list)
    source: str = "text"  # text | ai

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, Decimal | date):
                d[k] = str(v) if isinstance(v, Decimal) else v.isoformat()
        d["lines"] = [{k: (str(v) if isinstance(v, Decimal) else v) for k, v in ln.items()} for ln in d["lines"]]
        return d


def pdf_text(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page in reader.pages[:20]:
        try:
            pages.append(page.extract_text(extraction_mode="layout") or "")
        except Exception:  # some broken PDFs fail in layout mode only
            pages.append(page.extract_text() or "")
    return "\n".join(pages)


def read(data: bytes, name: str) -> Invoice:
    inv = Invoice(file=name, sha256=hashlib.sha256(data).hexdigest())
    try:
        text = pdf_text(data)
    except Exception:
        text = ""
    if len(re.sub(r"\s", "", text)) < 30:
        inv.has_text = False
        return inv
    parse_text(text, inv)
    return inv


def _amounts(s: str) -> list[tuple[int, Decimal]]:
    out = []
    for m in AMOUNT_RE.finditer(s):
        v = to_decimal(m.group(0))
        if v is not None:
            out.append((m.start(), v))
    return out


def _label(line: str, words: list[str]) -> str | None:
    low = line.lower()
    for w in words:
        if re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", low):
            return w
    return None


def _cells(line: str) -> list[str]:
    return [c.group(0) for c in re.finditer(r"\S+(?: \S+)*", line.replace(" ", " ")) if c.group(0)]


def _split_cells(line: str) -> list[str]:
    return [c for c in re.split(r"\s{2,}", line.strip()) if c]


def _is_amount(cell: str) -> bool:
    return bool(re.fullmatch(r"-?[\d  .,']+", cell)) and to_decimal(cell) is not None


def parse_text(text: str, inv: Invoice) -> None:
    lines = [ln.rstrip() for ln in text.replace(" ", " ").splitlines()]
    nonempty = [ln for ln in lines if ln.strip()]
    low_all = text.lower()

    # ---- ids, vendor
    for ln in lines:
        m = TAX_ID.search(ln)
        if m:
            inv.vendor_id = m.group(2)
            kind = m.group(1)
            inv.id_kind = "BIN" if kind in KZ_ID else "INN" if kind == "ИНН" else "VAT"
            break
    for ln in lines:
        lab = _label(ln.split("  ")[0], VENDOR)
        if lab:
            rest = re.split(rf"{re.escape(lab)}\s*:?", ln.strip(), maxsplit=1, flags=re.I)[-1]
            rest = TAX_ID.sub("", rest).strip(" ,:")
            if rest:
                inv.vendor = _split_cells(rest)[0].strip(" ,")
                break
    if not inv.vendor:  # letterhead: the first line, left column
        first = TAX_ID.sub("", _split_cells(nonempty[0])[0]).strip(" ,") if nonempty else ""
        if not re.search(r"(invoice|счет|счёт|шот|bill|receipt|чек)\b", first, re.I) and not _label(first, TOTAL):
            inv.vendor = first

    # ---- number and dates
    issued_line = None
    for ln in lines:
        cells = _split_cells(ln)
        for k, cell in enumerate(cells):
            if inv.number or re.match(r"(ФП|ФД|ККМ)", cell):
                continue
            if re.fullmatch(r"(?:Invoice|Bill)\s*(?:No\.?|Number|#)\s*:?", cell, re.I) and k + 1 < len(cells):
                inv.number = cells[k + 1].split()[0]
                continue
            m = NUMBER.search(cell)
            if m:
                inv.number = m.group(1)
                d = parse_date(cell[m.end() :])
                if d:
                    inv.date, issued_line = d, ln
    for ln in lines:
        cells = _split_cells(ln)
        for k, cell in enumerate(cells):
            lab = _label(cell, DUE)
            if lab and not inv.due_date:
                tail = cell.lower().split(lab, 1)[1] + " " + " ".join(cells[k + 1 : k + 2])
                inv.due_date = parse_date(tail)
            elif not inv.date and _label(cell, ISSUED) and not _label(cell, DUE):
                tail = cell.lower().split(_label(cell, ISSUED), 1)[1] + " " + " ".join(cells[k + 1 : k + 2])
                inv.date = parse_date(tail)
    if not inv.date:  # receipts: the first date on the page
        for ln in lines:
            if ln is not issued_line and not _label(ln, DUE) and (d := parse_date(ln)):
                inv.date = d
                break

    # ---- totals block
    totals_start = None
    found: dict[str, tuple[str, Decimal]] = {}
    for i, ln in enumerate(lines):
        if TAX_ID.search(ln) or (NUMBER.search(ln) and not _label(ln, TOTAL + SUBTOTAL)):
            continue
        amts = _amounts(ln)
        head = re.split(r"\d", ln, maxsplit=1)[0] if amts else ln
        is_vat = _label(head, VAT)
        no_vat = _label(ln, NO_VAT)
        role = None
        if _label(head, TOTAL) and not _label(head, ["subtotal", "sub-total"]):
            role = "total"
        elif _label(head, SUBTOTAL):
            role = "subtotal"
        elif is_vat or no_vat:
            role = "vat"
        if not role:
            continue
        if role == "vat":
            pct = re.search(r"(\d{1,2}(?:[.,]\d+)?)\s*%", ln)
            if no_vat and not pct:
                found.setdefault("vat", ("none", Decimal(0)))
                inv.vat_rate = Decimal(0)
            elif amts:
                vals = [v for p, v in amts if not (pct and pct.start() <= p < pct.end())]
                if vals:
                    found.setdefault("vat", (head.lower(), vals[-1]))
                if pct:
                    inv.vat_rate = to_decimal(pct.group(1))
            if totals_start is None and amts:
                totals_start = i
            continue
        if not amts:
            continue
        if totals_start is None:
            totals_start = i
        if role == "total" and "total" in found:
            continue
        found.setdefault(role, (head.lower(), amts[-1][1]))
    if "total" in found:
        inv.total = found["total"][1]
        if "subtotal" in found:
            inv.subtotal = found["subtotal"][1]
    elif "subtotal" in found:  # "ИТОГО" alone is the total on a receipt
        inv.total = found["subtotal"][1]
    if "vat" in found:
        inv.vat = found["vat"][1]
        lab = found["vat"][0]
        inv.vat_included = bool(re.search(r"в том числе|в т\.ч\.|оның ішінде|incl", lab))
    elif inv.total is not None:
        inv.vat, inv.vat_rate = Decimal(0), inv.vat_rate if inv.vat_rate is not None else Decimal(0)
    if inv.vat_rate is None and inv.vat == 0:
        inv.vat_rate = Decimal(0)
    if inv.vat_included is None and inv.total is not None and inv.subtotal is not None:
        inv.vat_included = inv.subtotal == inv.total
    if inv.vat_included is None:
        inv.vat_included = inv.subtotal is None

    # ---- currency
    hits = []
    for code, signs in CURRENCY.items():
        for s in signs:
            for m in re.finditer(re.escape(s) if not s.isalpha() else rf"(?<![a-zа-я]){s}(?![a-zа-я])", low_all):
                hits.append((m.start(), code))
    if hits:
        inv.currency = sorted(hits)[0][1] if len({c for _, c in hits}) == 1 else _currency_near_total(lines, hits)
    elif inv.id_kind == "BIN":
        inv.currency = "KZT"
    elif inv.id_kind == "INN":
        inv.currency = "RUB"

    # ---- line items
    end = totals_start if totals_start is not None else len(lines)
    start = 0
    for i, ln in enumerate(lines[:end]):
        if TABLE_HEAD.search(ln) and len(_split_cells(ln)) >= 3:
            start = i + 1
    prev = ""
    for ln in lines[start:end]:
        if not ln.strip():
            continue
        m = re.match(r"^\s*(\d+(?:[.,]\d+)?)\s*[xх×*]\s*([\d  .,']+?)\s{2,}([\d  .,']+)\s*$", ln)
        if m:  # receipt: "2 x 1 500,00      3 000,00" under the item's name
            q, p, a = to_decimal(m.group(1)), to_decimal(m.group(2)), to_decimal(m.group(3))
            if None not in (q, p, a):
                inv.lines.append(Line(prev.strip(), q, p, a))
            prev = ""
            continue
        row = _table_row(ln)
        if row:
            inv.lines.append(row)
            prev = ""
        else:
            prev = ln


def _currency_near_total(lines: list[str], hits: list[tuple[int, str]]) -> str:
    for ln in lines:
        if _label(ln, TOTAL):
            for code, signs in CURRENCY.items():
                if any(s in ln.lower() for s in signs):
                    return code
    for ln in lines:
        if "currency" in ln.lower() or "валюта" in ln.lower():
            for code, signs in CURRENCY.items():
                if any(s in ln.lower() for s in signs):
                    return code
    return sorted(hits)[0][1]


def _table_row(ln: str) -> Line | None:
    cells = _split_cells(ln)
    nums = [(k, to_decimal(c)) for k, c in enumerate(cells) if _is_amount(c)]
    if len(nums) < 2:
        return None
    amount_k, amount = nums[-1]
    if amount_k != len(cells) - 1 or amount is None:
        return None
    best = None
    others = nums[:-1]
    for i, (kq, q) in enumerate(others):
        for kp, p in others:
            if kp == kq or q is None or p is None or q == 0:
                continue
            if abs(q * p - amount) <= Decimal("0.05"):
                score = (kp == amount_k - 1 or kp == others[-1][0], -i)
                if best is None or score > best[0]:
                    best = (score, q, p, kq, kp)
    if best is None:
        if len(others) == 1 and others[0][1] == amount:  # "1  Item  5 000"
            q, p = Decimal(1), amount
            used = {others[0][0]}
        else:
            return None
    else:
        _, q, p, kq, kp = best
        used = {kq, kp}
    words = [c for k, c in enumerate(cells) if k not in used and k != amount_k and not _is_amount(c)]
    words = [w for w in words if w.lower() not in ("шт", "шт.", "дана", "pcs", "ед", "ед.", "усл", "усл.", "hr", "кг")]
    if not words:
        return None
    return Line(max(words, key=len), q, p, amount)
