"""Event-time window assignment."""

from __future__ import annotations

# name -> (size_ms, slide_ms). Tumbling windows have size == slide.
OPS: dict[str, tuple[int, int]] = {
    "tumbling_1m": (60_000, 60_000),
    "hopping_5m": (300_000, 60_000),
}


def assign(ts: int, size: int, slide: int) -> list[int]:
    """Start times of every window [start, start + size) that contains ts."""
    last = ts - ts % slide
    first = last - size + slide
    return list(range(first, last + 1, slide))
