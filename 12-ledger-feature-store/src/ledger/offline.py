"""The offline engine: builds training sets with a vectorized as-of join.

For each (customer, time) row and each aggregate, it finds the customer's events that were
*visible* at that time (available_at <= t, not just happened_at <= t), then aggregates the ones
inside the trailing window. Everything is binary search over sorted arrays, so a training set of
tens of thousands of rows takes milliseconds.

Two common mistakes are implemented too, so their effect can be measured:
- "event_time": joins on when events happened and ignores when they became visible.
- "snapshot": joins today's feature values onto every historical label.
"""

from __future__ import annotations

import numpy as np

from .registry import AGGREGATES, DAY, Aggregate, derive
from .simulate import World

SPAN = 2**32
MODES = ("pit", "event_time", "snapshot")


class OfflineStore:
    def __init__(self, world: World):
        self.world = world
        self._index: dict[tuple, dict[str, np.ndarray]] = {}
        for agg in AGGREGATES:
            key = (agg.source, agg.where)
            if key in self._index:
                continue
            src = world.sources[agg.source]
            mask = np.ones(len(src["ts"]), dtype=bool)
            if agg.where:
                mask = src[agg.where[0]] == agg.where[1]
            c, ts, av = src["customer"][mask], src["ts"][mask], src["avail"][mask]
            # Data contract: within a customer, events sorted by time are also sorted by availability.
            same = c[1:] == c[:-1]
            if np.any(same & (av[1:] < av[:-1])):
                raise ValueError(f"{agg.source}: availability is not monotone in event time")
            entry = {"ck_ts": c * SPAN + ts, "ck_av": c * SPAN + av, "ts": np.append(ts, -1)}  # -1: sentinel
            for f in {a.field for a in AGGREGATES if a.source == agg.source and a.field}:
                entry["cum_" + f] = np.concatenate([[0], np.cumsum(src[f][mask])])
            self._index[key] = entry

    def raw(self, customers: np.ndarray, t: np.ndarray, mode: str = "pit") -> dict[str, np.ndarray]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        q = np.asarray(t, dtype=np.int64)
        if mode == "snapshot":
            q = np.full_like(q, self.end_time)
        base = customers.astype(np.int64) * SPAN
        out = {}
        for agg in AGGREGATES:
            out[agg.name] = self._one(self._index[(agg.source, agg.where)], agg, base, q, mode)
        return out

    def features(self, customers: np.ndarray, t: np.ndarray, mode: str = "pit") -> np.ndarray:
        raw = self.raw(customers, t, mode)
        at = np.full(len(t), self.end_time, dtype=np.int64) if mode == "snapshot" else np.asarray(t)
        w = self.world
        return derive(raw, at, w.signup_ts[customers], w.plan_plus[customers])

    @property
    def end_time(self) -> int:
        return max(int(s["avail"].max()) for s in self.world.sources.values())

    @staticmethod
    def _one(ix: dict, agg: Aggregate, base: np.ndarray, q: np.ndarray, mode: str) -> np.ndarray:
        visible = ix["ck_ts"] if mode == "event_time" else ix["ck_av"]
        end = np.searchsorted(visible, base + q, side="right")
        first = np.searchsorted(ix["ck_ts"], base, side="left")
        if agg.op == "last":
            has = end > first
            return np.where(has, ix["ts"][end - 1], -1)
        start = np.searchsorted(ix["ck_ts"], base + q - agg.window_days * DAY, side="right")
        start = np.minimum(np.maximum(start, first), end)
        if agg.op == "count":
            return end - start
        cum = ix["cum_" + agg.field]
        return cum[end] - cum[start]
