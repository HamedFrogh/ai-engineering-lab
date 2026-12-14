"""Gates and the Markdown report."""

from __future__ import annotations

import json
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"


def gates(r: dict) -> dict[str, bool]:
    eo, alo, amo = (r["crash_runs"][m] for m in ("exactly_once", "at_least_once", "at_most_once"))
    u = r["uncrashed"]
    tp = {row["checkpoint_every_batches"]: row["events_per_s"] for row in r["throughput"]}
    sc = r["schema_changes"]
    return {
        "exactly-once results identical after 6 kills": eo["windows_identical_to_uncrashed_run"] and eo["kills"] >= 6,
        "every event in its window or the late table": u["mismatched_windows"] == 0 and eo["mismatched_windows"] == 0,
        "distinct users exact": u["distinct_users_wrong"] == 0 and eo["distinct_users_wrong"] == 0,
        "at-least-once double counts (crash test bites)": alo["event_error"] > 0,
        "at-most-once loses events (crash test bites)": amo["event_error"] < 0,
        "every duplicate dropped, every bad record dead-lettered": (
            u["duplicates_dropped"] == r["injected"]["duplicates"] and u["dead_letters"] == r["injected"]["malformed"]
        ),
        "processing-time buckets visibly wrong (>= 1%)": r["processing_time"]["count_error"] >= 0.01,
        "dedupe state bounded (<= 50% of ids)": u["max_ids_remembered"] <= 0.5 * r["events"],
        "throughput >= 5,000 records/s at the default checkpoint": tp.get(5, 0) >= 5_000,
        "breaking schema changes rejected": (
            sc["add optional field with default"] == "accepted"
            and sum(v.startswith("rejected") for v in sc.values()) == len(sc) - 1
        ),
    }


def markdown(r: dict) -> str:
    g = gates(r)
    u, inj = r["uncrashed"], r["injected"]
    lines = [
        "# Conduit benchmark",
        "",
        f"One simulated hour: {r['events']:,} events from 5,000 users in {r['partitions']} partitions, "
        f"{r['records']:,} records after faults. Injected: {inj['offline']:,} events from phones that were "
        f"offline 15 s to 10 min, {inj['duplicates']:,} producer retries, {inj['malformed']:,} malformed records, "
        f"and a schema v2 rollout ({inj['schema_v2']:,} events).",
        "",
        "## Crashes",
        "",
        "Each run is a real process killed with os._exit(137) after a set number of batches, six times, "
        "then restarted from its last checkpoint.",
        "",
        "| Guarantee | Kills | Tumbling events counted | Truth | Error | Windows wrong | Same as uncrashed run |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode in ("at_most_once", "at_least_once", "exactly_once"):
        m = r["crash_runs"][mode]
        lines.append(
            f"| {mode.replace('_', '-')} | {m['kills']} | {m['tumbling_events_counted']:,} | "
            f"{m['tumbling_events_truth']:,} | {m['event_error']:+,} | {m['mismatched_windows']} of {m['windows']} | "
            f"{'yes' if m['windows_identical_to_uncrashed_run'] else 'no'} |"
        )
    late = u["late"]
    pt = r["processing_time"]
    lines += [
        "",
        "## Event time",
        "",
        f"- Windows emitted: {u['windows_emitted']:,}, of which {u['late_updates_emitted']} were re-emitted "
        "because a late but allowed event changed them.",
        f"- Late beyond the {r['config']['allowed_lateness_ms'] // 1000} s allowed lateness, sent to the late table: "
        f"{late.get('tumbling_1m', 0):,} (1-minute windows), {late.get('hopping_5m', 0):,} window slots "
        "(5-minute windows, every minute).",
        f"- Every window checked against a batch recomputation: {u['mismatched_windows']} of {u['windows']:,} "
        "differ once late events are added back.",
        f"- Bucketing by arrival time instead: {pt['events_in_wrong_minute']:.1%} of events land in the wrong "
        f"minute and per-minute counts are off by {pt['count_error']:.1%} in total.",
        f"- Duplicates dropped: {u['duplicates_dropped']:,}. Dead letters: {u['dead_letters']}. "
        f"Most event ids remembered at once: {u['max_ids_remembered']:,} of {r['events']:,}.",
        "",
        "## Cost of checkpoints (exactly-once)",
        "",
        "| Checkpoint every | Records/s | Most records replayed after a crash |",
        "|---|---|---|",
    ]
    for row in r["throughput"]:
        lines.append(
            f"| {row['checkpoint_every_batches']} batches ({row['records_per_checkpoint']:,} records) | "
            f"{row['events_per_s']:,} | {row['max_replay_records_after_crash']:,} |"
        )
    lines += ["", "## Schema changes (FULL compatibility)", ""]
    lines += [f"- {k}: {v}" for k, v in r["schema_changes"].items()]
    lines += ["", "## Gates", ""]
    lines += [f"- {'PASS' if ok else 'FAIL'}: {name}" for name, ok in g.items()]
    return "\n".join(lines) + "\n"


def write(r: dict) -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "report.json").write_text(json.dumps(r, indent=2) + "\n")
    (ARTIFACTS / "report.md").write_text(markdown(r))


def load() -> dict:
    return json.loads((ARTIFACTS / "report.json").read_text())
