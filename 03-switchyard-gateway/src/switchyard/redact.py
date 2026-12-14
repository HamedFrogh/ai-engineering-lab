"""Remove personal data and secrets from prompts before they leave for a third-party provider."""

from __future__ import annotations

import re
from collections import Counter


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SECRET = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|gh[pousr]_[A-Za-z0-9]{30,}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,})\b"
)
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,4})?\b")
CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
PHONE = re.compile(r"(?<![\w+(])\+?\(?\d[\d ().-]{7,}\d\b")
IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")


def _looks_like_phone(s: str) -> bool:
    digits = re.sub(r"\D", "", s)
    return 9 <= len(digits) <= 15 and (s.startswith("+") or bool(re.search(r"[ ().-]", s)))


def redact(text: str) -> tuple[str, Counter[str]]:
    """Replace matches with typed placeholders like [EMAIL] and count what was removed."""
    counts: Counter[str] = Counter()

    def sub(pattern: re.Pattern[str], label: str, s: str, check=None) -> str:
        def repl(match: re.Match[str]) -> str:
            if check and not check(match.group(0)):
                return match.group(0)
            counts[label] += 1
            return f"[{label}]"

        return pattern.sub(repl, s)

    text = sub(SECRET, "SECRET", text)
    text = sub(EMAIL, "EMAIL", text)
    text = sub(IBAN, "IBAN", text)
    text = sub(CARD, "CARD", text, check=lambda s: _luhn_ok(re.sub(r"\D", "", s)))
    text = sub(IPV4, "IP", text)
    # Phone last: 9-15 digits written like a phone number (a leading + or separators), so plain
    # order numbers, dates and prices survive. A bare run of digits is not treated as a phone.
    text = sub(PHONE, "PHONE", text, check=_looks_like_phone)
    return text, counts
