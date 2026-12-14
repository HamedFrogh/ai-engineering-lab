"""The benchmark behind the report: one simulated hour of clickstream, processed by real
subprocesses that are killed mid-run (SIGKILL-style, os._exit) and restarted, under each delivery
guarantee, then checked against a batch recomputation of the same data."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from .log import Log
from .processor import Config, Processor
from .schema import V2, Registry
from .simulate import simulate
from .sink import Sink
from .windows import OPS, assign

# Each process lifetime dies after this many batches; the last one runs to the end.
CRASH_SCHEDULE = [9, 14, 7, 17, 11, 6]
CHECKPOINT_INTERVALS = [1, 5, 25]


def run_with_crashes(log_dir: Path, db: Path, mode: str, schedule: list[int]) -> dict:
    restarts = 0
    for crash_at in [*schedule, 0]:
        cmd = [sys.executable, "-m", "conduit.cli", "process", "--log", str(log_dir), "--db", str(db), "--mode", mode]
        if crash_at:
            cmd += ["--crash-at", str(crash_at)]
        code = subprocess.run(cmd, check=False, capture_output=True, text=True).returncode
        if crash_at and code != 137:
            raise RuntimeError(f"{mode}: expected a crash after {crash_at} batches, exit code {code}")
        if not crash_at and code != 0:
            raise RuntimeError(f"{mode}: final run failed with exit code {code}")
        restarts += bool(crash_at)
    return {"kills": restarts}


def batch_truth(log: Log) -> dict:
    """Recompute every window from the whole log at once, with no streaming at all."""
    reg = Registry()
    seen: set[str] = set()
    truth: dict = defaultdict(lambda: [0, 0, 0, set()])
    arrivals = []
    for p in range(log.partitions):
        for rec in log.read(p, 0, log.size(p)):
            ev, _ = reg.decode(rec["value"])
            if ev is None or ev.event_id in seen:
                continue
            seen.add(ev.event_id)
            arrivals.append((ev, rec["arrival"]))
            for op, (size, slide) in OPS.items():
                for start in assign(ev.ts, size, slide):
                    t = truth[(op, ev.region, start)]
                    t[0] += 1
                    if ev.kind == "purchase":
                        t[1] += 1
                        t[2] += ev.usd_cents
                    t[3].add(ev.user)
    return {"windows": truth, "arrivals": arrivals, "events": len(seen)}


def accounting(sink: Sink, truth: dict) -> dict:
    """Per window: what the stream emitted plus what it routed to the late table, against the truth."""
    stream = {(r["op"], r["key"], r["start"]): r for r in sink.windows()}
    late: dict = defaultdict(lambda: [0, 0, 0])
    for op, start, key, kind, cents in sink.db.execute("SELECT op, start, key, kind, revenue_cents FROM late"):
        lt = late[(op, key, start)]
        lt[0] += 1
        if kind == "purchase":
            lt[1] += 1
            lt[2] += cents
    mismatched, users_checked, users_wrong = 0, 0, 0
    events_stream = events_truth = 0
    for k, (ev, pu, rev, users) in truth["windows"].items():
        r = stream.get(k)
        got = (r["events"], r["purchases"], r["revenue_cents"]) if r else (0, 0, 0)
        lt = late.get(k, [0, 0, 0])
        if (got[0] + lt[0], got[1] + lt[1], got[2] + lt[2]) != (ev, pu, rev):
            mismatched += 1
        if k[0] == "tumbling_1m":
            events_stream += got[0] + lt[0]
            events_truth += ev
        if r and k not in late:
            users_checked += 1
            users_wrong += r["users"] != len(users)
    extra = sum(1 for k in stream if k not in truth["windows"])
    return {
        "windows": len(truth["windows"]),
        "mismatched_windows": mismatched + extra,
        "tumbling_events_counted": events_stream,
        "tumbling_events_truth": events_truth,
        "event_error": events_stream - events_truth,
        "distinct_users_checked": users_checked,
        "distinct_users_wrong": users_wrong,
    }


def processing_time_error(truth: dict) -> dict:
    """What a dashboard bucketing by arrival time (processing time) would have shown instead."""
    by_arrival: dict = defaultdict(int)
    by_event: dict = defaultdict(int)
    moved = 0
    for ev, arrival in truth["arrivals"]:
        a, e = arrival - arrival % 60_000, ev.ts - ev.ts % 60_000
        by_arrival[(ev.region, a)] += 1
        by_event[(ev.region, e)] += 1
        moved += a != e
    keys = set(by_arrival) | set(by_event)
    err = sum(abs(by_arrival[k] - by_event[k]) for k in keys) / max(1, sum(by_event.values()))
    return {"events_in_wrong_minute": moved / len(truth["arrivals"]), "count_error": err}


def throughput(log_dir: Path, tmp: Path) -> list[dict]:
    rows = []
    for k in CHECKPOINT_INTERVALS:
        sink = Sink(tmp / f"tp-{k}.db")
        pr = Processor(Log(log_dir), sink, Config(mode="exactly_once", checkpoint_every=k))
        t0 = time.perf_counter()
        pr.run()
        dt = time.perf_counter() - t0
        rows.append(
            {
                "checkpoint_every_batches": k,
                "records_per_checkpoint": k * pr.cfg.batch_size,
                "events_per_s": round(pr.counters["records"] / dt),
                "max_replay_records_after_crash": k * pr.cfg.batch_size,
            }
        )
        sink.close()
    return rows


def schema_checks() -> dict:
    cases = {
        "add optional field with default": {**V2, "coupon": {"type": "str", "required": False, "default": ""}},
        "drop required field 'region'": {k: v for k, v in V2.items() if k != "region"},
        "change 'amount_cents' to string": {**V2, "amount_cents": {"type": "str", "required": True}},
        "add required field without default": {**V2, "session": {"type": "str", "required": True}},
    }
    out = {}
    for name, fields in cases.items():
        try:
            Registry().register(fields)
            out[name] = "accepted"
        except ValueError as e:
            out[name] = f"rejected: {e}"
    return out


def run(n_events: int = 100_000) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="conduit-bench-"))
    log_dir = tmp / "log"
    injected = simulate(log_dir, n_events=n_events)
    log = Log(log_dir)
    truth = batch_truth(log)

    clean_db = tmp / "clean.db"
    clean = Processor(Log(log_dir), Sink(clean_db), Config(mode="exactly_once"))
    clean.run()
    clean_stats = clean.stats()
    clean.sink.close()
    clean_rows = Sink(clean_db).windows()

    modes = {}
    for mode in ("at_most_once", "at_least_once", "exactly_once"):
        db = tmp / f"{mode}.db"
        info = run_with_crashes(log_dir, db, mode, CRASH_SCHEDULE)
        sink = Sink(db)
        acc = accounting(sink, truth)
        rows = sink.windows()
        same = sum(a == b for a, b in zip(rows, clean_rows, strict=False)) if len(rows) == len(clean_rows) else 0
        modes[mode] = {
            **info,
            **acc,
            "windows_identical_to_uncrashed_run": same == len(clean_rows) and len(rows) == len(clean_rows),
            "windows_differing_from_uncrashed_run": len(clean_rows) - same,
        }
        sink.close()

    clean_acc = accounting(Sink(clean_db), truth)
    late_updates = sum(1 for r in clean_rows if r["version"] > 1)
    return {
        "events": n_events,
        "records": injected["records"],
        "partitions": log.partitions,
        "injected": injected,
        "config": {
            "batch_size": Config.batch_size,
            "checkpoint_every_batches": Config.checkpoint_every,
            "out_of_orderness_ms": Config.out_of_orderness_ms,
            "allowed_lateness_ms": Config.allowed_lateness_ms,
            "dedupe_retention_ms": Config.dedupe_retention_ms,
            "windows": {k: {"size_ms": v[0], "slide_ms": v[1]} for k, v in OPS.items()},
        },
        "uncrashed": {
            **clean_acc,
            "valid": clean_stats["valid"],
            "duplicates_dropped": clean_stats["duplicates"],
            "dead_letters": clean_stats["dead_letters"],
            "late": clean_stats["late"],
            "windows_emitted": len(clean_rows),
            "late_updates_emitted": late_updates,
            "max_ids_remembered": clean_stats["max_ids_remembered"],
        },
        "crash_runs": modes,
        "processing_time": processing_time_error(truth),
        "throughput": throughput(log_dir, tmp),
        "schema_changes": schema_checks(),
    }
