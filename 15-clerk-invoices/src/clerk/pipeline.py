"""One batch: read every file, let the AI reader help where the text reader could not (if it is switched on),
then run the checks across the batch (so duplicates inside it are caught)."""

from __future__ import annotations

from . import llm
from .checks import Result, check_all
from .extract import read

NEEDED = ("total", "date", "vendor", "number")


def process(files: list[tuple[str, bytes]], client=None) -> list[Result]:
    invoices = []
    for name, data in files:
        inv = read(data, name)
        needs_help = not inv.has_text or any(getattr(inv, f) in (None, "") for f in NEEDED) or not inv.lines
        invoices.append(llm.maybe_read(inv, data, needs_help, client))
    return check_all(invoices)
