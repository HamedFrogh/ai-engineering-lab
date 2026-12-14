"""The stream processor: keyed event-time windows with watermarks, allowed lateness, a late side
output, deduplication, dead letters, checkpoints and three delivery guarantees.

One step reads a batch from one partition (round robin), validates and deduplicates each record,
adds it to every window it belongs to, advances the watermark, fires windows the watermark has
passed, re-fires fired windows that a late-but-allowed event changed, and purges windows once no
event can change them any more. Events for purged windows go to the late table instead of being
dropped silently.

Delivery modes differ only in the order of "commit my position" and "write my results":
- at_most_once: commit position first, then process. A crash loses the batch.
- at_least_once: write results as increments, then checkpoint. A crash replays and counts twice.
- exactly_once: stage results and commit them with state and position in one transaction.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass

from .log import Log
from .schema import Registry
from .sink import Sink
from .windows import OPS, assign

END_OF_TIME = 2**62
MODES = ("at_most_once", "at_least_once", "exactly_once")


class SimulatedCrash(Exception):
    """Raised by test hooks to stop the processor the way a kill would."""


@dataclass
class Config:
    mode: str = "exactly_once"
    batch_size: int = 500
    checkpoint_every: int = 5  # batches
    out_of_orderness_ms: int = 5_000  # bounded-delay watermark
    allowed_lateness_ms: int = 120_000  # how long a fired window still accepts late events
    dedupe_retention_ms: int = 900_000  # how long an event id is remembered, in event time
    idle_timeout_s: float | None = None  # processing time after which a quiet partition stops holding the watermark


class Window:
    __slots__ = ("dirty", "events", "fired", "purchases", "revenue", "users", "version")

    def __init__(self) -> None:
        self.events = self.purchases = self.revenue = self.version = 0
        self.users: set[str] = set()
        self.fired = self.dirty = False

    def values(self) -> tuple[int, int, int, int]:
        return self.events, self.purchases, self.revenue, len(self.users)


class Processor:
    def __init__(
        self,
        log: Log,
        sink: Sink,
        config: Config | None = None,
        registry: Registry | None = None,
        hook: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.log, self.sink = log, sink
        self.cfg = config or Config()
        if self.cfg.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.registry = registry or Registry()
        self.hook = hook or (lambda phase: None)
        self.clock = clock
        self.end_of_input = False
        n = log.partitions
        self.offsets = [0] * n
        self.rr = 0
        self.part_max: list[int | None] = [None] * n
        self.wm: int | None = None
        self.batches = 0
        self.counters = {"records": 0, "valid": 0, "duplicates": 0, "dead_letters": 0, "emitted": 0, "late": {}}
        self.windows: dict[tuple[str, str, int], Window] = {}
        self.emitted: dict[tuple[str, str, int], tuple[int, int, int, int]] = {}
        self.seen: dict[str, int] = {}
        self.max_seen = 0
        self.last_activity = [self.clock()] * n
        self._late: list[tuple] = []
        self._dead: list[tuple] = []
        self._staged: tuple[list[tuple], list[tuple], list[tuple]] = ([], [], [])
        saved = sink.load_checkpoint()
        if saved:
            self._restore(saved)

    # ------------------------------------------------------------------ state
    def snapshot(self) -> dict:
        return {
            "offsets": self.offsets,
            "rr": self.rr,
            "part_max": self.part_max,
            "wm": self.wm,
            "batches": self.batches,
            "counters": self.counters,
            "max_seen": self.max_seen,
            "windows": [
                [op, key, start, w.events, w.purchases, w.revenue, sorted(w.users), w.fired, w.version, w.dirty]
                for (op, key, start), w in self.windows.items()
            ],
            "emitted": [[*k, *v] for k, v in self.emitted.items()],
            "seen": list(self.seen.items()),
        }

    def _restore(self, s: dict) -> None:
        self.offsets, self.rr, self.part_max, self.wm = s["offsets"], s["rr"], s["part_max"], s["wm"]
        self.batches, self.counters, self.max_seen = s["batches"], s["counters"], s["max_seen"]
        for op, key, start, ev, pu, rev, users, fired, version, dirty in s["windows"]:
            w = Window()
            w.events, w.purchases, w.revenue, w.users = ev, pu, rev, set(users)
            w.fired, w.version, w.dirty = fired, version, dirty
            self.windows[(op, key, start)] = w
        self.emitted = {(op, key, start): (a, b, c, d) for op, key, start, a, b, c, d in s["emitted"]}
        self.seen = dict(s["seen"])

    # ------------------------------------------------------------------- loop
    def run(self, end_of_input: bool = True) -> None:
        self.end_of_input = end_of_input
        while self.step():
            pass

    def _next_partition(self) -> int | None:
        n = self.log.partitions
        for i in range(n):
            p = (self.rr + i) % n
            if self.log.size(p) > self.offsets[p]:
                return p
        return None

    def step(self) -> bool:
        p = self._next_partition()
        if p is None:
            if self.end_of_input and self.wm != END_OF_TIME:
                self.wm = END_OF_TIME
                rows = self._fire()
                self._evict()
                self._finish(rows, force_checkpoint=True)
                return True
            if self._advance_watermark():  # idle partitions may release the watermark
                rows = self._fire()
                self._evict()
                self._finish(rows, force_checkpoint=True)
            return False
        off = self.offsets[p]
        records = self.log.read(p, off, self.cfg.batch_size)
        self.offsets[p] = off + len(records)
        self.rr = (p + 1) % self.log.partitions
        self.batches += 1
        if self.cfg.mode == "at_most_once":
            # The position moves before the work is done: a crash from here on skips this batch.
            self.sink.write_checkpoint(self.snapshot())  # state before the batch, offsets after it
            self.sink.commit()
        self.last_activity[p] = self.clock()
        self._apply(p, off, records)
        self._advance_watermark()
        rows = self._fire()
        self._evict()
        self._finish(rows)
        return True

    # -------------------------------------------------------------- per record
    def _apply(self, p: int, first_offset: int, records: list[dict]) -> None:
        late_ms = self.cfg.allowed_lateness_ms
        for i, rec in enumerate(records):
            self.counters["records"] += 1
            event, reason = self.registry.decode(rec.get("value"))
            if event is None:
                self.counters["dead_letters"] += 1
                self._dead.append((p, first_offset + i, reason, _raw(rec.get("value"))))
                continue
            if event.event_id in self.seen:
                self.counters["duplicates"] += 1
                continue
            self.seen[event.event_id] = event.ts
            self.counters["valid"] += 1
            pm = self.part_max[p]
            if pm is None or event.ts > pm:
                self.part_max[p] = event.ts
            purchase = event.kind == "purchase"
            for op, (size, slide) in OPS.items():
                for start in assign(event.ts, size, slide):
                    if self.wm is not None and start + size + late_ms <= self.wm:
                        self.counters["late"][op] = self.counters["late"].get(op, 0) + 1
                        self._late.append(
                            (op, start, event.event_id, event.region, event.ts, event.kind, event.usd_cents)
                        )
                        continue
                    key = (op, event.region, start)
                    w = self.windows.get(key)
                    if w is None:
                        w = self.windows[key] = Window()
                    w.events += 1
                    if purchase:
                        w.purchases += 1
                        w.revenue += event.usd_cents
                    w.users.add(event.user)
                    if w.fired:
                        w.dirty = True
        self.max_seen = max(self.max_seen, len(self.seen))

    # -------------------------------------------------------------- watermark
    def _advance_watermark(self) -> bool:
        if self.wm == END_OF_TIME:
            return False
        now = self.clock()
        candidates = []
        for p in range(self.log.partitions):
            unread = self.log.size(p) > self.offsets[p]
            if self.part_max[p] is None:
                if unread:
                    return False  # a partition we have not heard from yet holds everyone back
                continue  # empty partition: nothing to wait for
            idle = (
                self.cfg.idle_timeout_s is not None
                and not unread
                and now - self.last_activity[p] >= self.cfg.idle_timeout_s
            )
            if not idle:
                candidates.append(self.part_max[p] - self.cfg.out_of_orderness_ms)
        if not candidates:
            return False
        new = min(candidates)
        if self.wm is None or new > self.wm:
            self.wm = new
            return True
        return False

    def _fire(self) -> list[tuple]:
        rows = []
        if self.wm is None:
            return rows
        for (op, key, start), w in self.windows.items():
            size = OPS[op][0]
            if start + size <= self.wm and (not w.fired or w.dirty):
                w.fired, w.dirty = True, False
                w.version += 1
                rows.append((op, key, start, start + size, *w.values(), w.version))
        self.counters["emitted"] += len(rows)
        return rows

    def _evict(self) -> None:
        if self.wm is None:
            return
        late_ms = self.cfg.allowed_lateness_ms
        done = [k for k in self.windows if k[2] + OPS[k[0]][0] + late_ms <= self.wm]
        for k in done:
            del self.windows[k]
        horizon = self.wm - self.cfg.dedupe_retention_ms
        if horizon > 0:
            self.seen = {i: ts for i, ts in self.seen.items() if ts > horizon}

    # ---------------------------------------------------------------- commits
    def _finish(self, rows: list[tuple], force_checkpoint: bool = False) -> None:
        mode = self.cfg.mode
        due = force_checkpoint or self.batches % self.cfg.checkpoint_every == 0
        late, dead = self._late, self._dead
        self._late, self._dead = [], []
        if mode == "at_most_once":
            self.sink.upsert(rows)
            self.sink.add_late(late)
            self.sink.add_dead(dead)
            self.sink.commit()
            self.hook("after_sink")
            if force_checkpoint:
                self.sink.write_checkpoint(self.snapshot())
                self.sink.commit()
        elif mode == "at_least_once":
            self.sink.increment(self._deltas(rows))
            self.emitted = {k: v for k, v in self.emitted.items() if k in self.windows}
            self.sink.add_late(late)
            self.sink.add_dead(dead)
            self.sink.commit()
            self.hook("after_sink")
            if due:
                self.sink.write_checkpoint(self.snapshot())
                self.sink.commit()
        else:
            staged_rows, staged_late, staged_dead = self._staged
            staged_rows.extend(rows)
            staged_late.extend(late)
            staged_dead.extend(dead)
            if not due:
                self.hook("after_sink")  # results exist only in memory: a crash here replays them
                return
            self.sink.upsert(staged_rows)
            self.sink.add_late(staged_late)
            self.sink.add_dead(staged_dead)
            self.sink.write_checkpoint(self.snapshot())
            self.hook("after_sink")  # a crash here rolls the whole transaction back
            self.sink.commit()
            self._staged = ([], [], [])

    def _deltas(self, rows: list[tuple]) -> list[tuple]:
        out = []
        for op, key, start, end, ev, pu, rev, users, version in rows:
            k = (op, key, start)
            last = self.emitted.get(k, (0, 0, 0, 0))
            self.emitted[k] = (ev, pu, rev, users)
            out.append((op, key, start, end, ev - last[0], pu - last[1], rev - last[2], users - last[3], version))
        return out

    # ---------------------------------------------------------------- reading
    def stats(self) -> dict:
        return {
            **self.counters,
            "watermark_ms": self.wm,
            "open_windows": len(self.windows),
            "ids_remembered": len(self.seen),
            "max_ids_remembered": self.max_seen,
            "offsets": list(self.offsets),
            "batches": self.batches,
        }


def _raw(value: object) -> str:
    text = json.dumps(value, default=str)
    return text[:500]
