"""Money and dates as people write them: "1 234 567,89", "1,234,567.89", "1.234,50", "14.12.2026",
"14 декабря 2026 г.", "December 14, 2026", "2026-12-14"."""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation

MONTHS = {
    "январ": 1,
    "феврал": 2,
    "март": 3,
    "апрел": 4,
    "ма": 5,
    "июн": 6,
    "июл": 7,
    "август": 8,
    "сентябр": 9,
    "октябр": 10,
    "ноябр": 11,
    "декабр": 12,
    "қаңтар": 1,
    "ақпан": 2,
    "наурыз": 3,
    "сәуір": 4,
    "мамыр": 5,
    "маусым": 6,
    "шілде": 7,
    "тамыз": 8,
    "қыркүйек": 9,
    "қазан": 10,
    "қараша": 11,
    "желтоқсан": 12,
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
AMOUNT_RE = re.compile(r"-?\d{1,3}(?:[   .,']\d{3})+(?:[.,]\d{1,2})?|-?\d+(?:[.,]\d{1,2})?")


def parse_amount(text: str) -> Decimal | None:
    """The amount in a piece of text, or None. Thousands separators may be space, comma, dot or apostrophe."""
    m = AMOUNT_RE.search(text.replace(" ", " "))
    if not m:
        return None
    return to_decimal(m.group(0))


def to_decimal(s: str) -> Decimal | None:
    s = s.strip().replace(" ", " ").replace(" ", " ").replace("'", " ")
    neg = s.startswith("-")
    s = s.lstrip("-")
    m = re.fullmatch(r"(.*?)([.,])(\d{1,2})", s)
    if m and not re.fullmatch(r"\d{1,3}([.,])\d{3}", s):  # "1,234" is a thousand, "1,23" is one and change
        whole, frac = m.group(1), m.group(3)
    else:
        whole, frac = s, "0"
    whole = re.sub(r"[ .,]", "", whole)
    if not whole.isdigit():
        return None
    try:
        v = Decimal(f"{whole}.{frac}")
    except InvalidOperation:
        return None
    return -v if neg else v


def all_amounts(text: str) -> list[Decimal]:
    out = []
    for m in AMOUNT_RE.finditer(text.replace(" ", " ")):
        v = to_decimal(m.group(0))
        if v is not None:
            out.append(v)
    return out


def parse_date(text: str) -> date | None:
    t = text.lower()
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", t)
    if m:
        return _mk(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.search(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4}|\d{2})\b", t)
    if m:
        y = int(m.group(3))
        return _mk(y + 2000 if y < 100 else y, int(m.group(2)), int(m.group(1)))
    m = re.search(r"\b(\d{1,2})\s+([a-zа-яёәғқңөұүһі]+)\.?,?\s+(\d{4})", t)
    if m and (mon := _month(m.group(2))):
        return _mk(int(m.group(3)), mon, int(m.group(1)))
    m = re.search(r"\b(\d{4})\s*(?:ж\.?|жылғы)?\s+(\d{1,2})\s+([а-яәғқңөұүһі]+)", t)  # "2026 жылғы 14 желтоқсан"
    if m and (mon := _month(m.group(3))):
        return _mk(int(m.group(1)), mon, int(m.group(2)))
    m = re.search(r"\b([a-z]{3,9})\.?\s+(\d{1,2}),?\s+(\d{4})", t)
    if m and (mon := _month(m.group(1))):
        return _mk(int(m.group(3)), mon, int(m.group(2)))
    return None


def _month(word: str) -> int | None:
    for k, v in sorted(MONTHS.items(), key=lambda kv: -len(kv[0])):
        if word.startswith(k) and (len(k) > 2 or word in ("мая", "май")):
            return v
    return None


def _mk(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None
