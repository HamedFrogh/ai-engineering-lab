"""The online engine: what a serving system does, one event at a time.

Events are ingested as they become visible. For each customer and each (source, filter) stream
the store keeps a buffer of the last 30 days of events plus the latest event time; a read
aggregates the buffer at request time. It shares feature definitions with the offline engine but
none of its code paths, so comparing the two is a real consistency check.
"""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

from .registry import AGGREGATES, DAY, FEATURES, derive

MAX_WINDOW = max(a.window_days or 0 for a in AGGREGATES) * DAY


class OnlineStore:
    def __init__(self, signup_ts: np.ndarray, plan_plus: np.ndarray):
        self.signup_ts, self.plan_plus = signup_ts, plan_plus
        self.streams = sorted({(a.source, a.where) for a in AGGREGATES}, key=str)
        self.buffers: dict[tuple, deque] = defaultdict(deque)  # (customer, stream) -> deque[(ts, fields)]
        self.last: dict[tuple, int] = {}
        self.clock = -(2**62)
        self.ingested = 0

    def ingest(self, source: str, customer: int, ts: int, avail: int, fields: dict) -> None:
        if avail < self.clock:
            raise ValueError("events must be ingested in availability order")
        self.clock = avail
        self.ingested += 1
        for stream in self.streams:
            src, where = stream
            if src != source or (where and fields.get(where[0]) != where[1]):
                continue
            key = (customer, stream)
            self.buffers[key].append((ts, fields))
            if ts > self.last.get(key, -1):
                self.last[key] = ts

    def raw(self, customer: int, t: int) -> dict[str, int]:
        out = {}
        for a in AGGREGATES:
            key = (customer, (a.source, a.where))
            if a.op == "last":
                out[a.name] = self.last.get(key, -1)
                continue
            buf = self.buffers.get(key)
            if buf:
                while buf and buf[0][0] <= t - MAX_WINDOW:
                    buf.popleft()
            lo = t - a.window_days * DAY
            items = [e for e in buf if lo < e[0] <= t] if buf else []
            out[a.name] = len(items) if a.op == "count" else sum(e[1][a.field] for e in items)
        return out

    def features(self, customer: int, t: int) -> dict[str, float]:
        raw = {k: np.array([v]) for k, v in self.raw(customer, t).items()}
        row = derive(raw, np.array([t]), self.signup_ts[[customer]], self.plan_plus[[customer]])[0]
        return dict(zip(FEATURES, row.tolist(), strict=True))

    def vector(self, customer: int, t: int) -> np.ndarray:
        raw = {k: np.array([v]) for k, v in self.raw(customer, t).items()}
        return derive(raw, np.array([t]), self.signup_ts[[customer]], self.plan_plus[[customer]])[0]


def event_stream(world) -> list[tuple[int, int, int, str, dict]]:
    """All events of all sources as (avail, ts, customer, source, fields), in the order they become visible."""
    events = []
    for name, s in world.sources.items():
        extra = [k for k in s if k not in ("customer", "ts", "avail")]
        cols = [s["avail"].tolist(), s["ts"].tolist(), s["customer"].tolist()] + [s[k].tolist() for k in extra]
        for row in zip(*cols, strict=True):
            events.append((row[0], row[1], row[2], name, dict(zip(extra, row[3:], strict=True))))
    events.sort(key=lambda e: e[0])
    return events
