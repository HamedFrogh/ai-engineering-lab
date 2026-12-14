"""Gates and the Markdown report."""

from __future__ import annotations

import json
from pathlib import Path

from .registry import validate

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
NAMES = {
    "pit": "point-in-time (Ledger)",
    "event_time": "joined on event time",
    "snapshot": "today's snapshot",
}


def gates(r: dict) -> dict[str, bool]:
    pit, ev, snap = (r["methods"][m] for m in ("pit", "event_time", "snapshot"))
    return {
        "training values identical to served values": pit["rows_with_any_feature_differing_from_served"] == 0,
        "offline AUC predicts production AUC (gap <= 0.005)": abs(pit["auc_gap"]) <= 0.005,
        "event-time join leaks (offline AUC >= 0.01 above production)": ev["auc_gap"] >= 0.01,
        "leaky pipeline wins offline but loses in production": (
            ev["offline_auc"] > pit["offline_auc"] and ev["production_auc"] < pit["production_auc"]
        ),
        "snapshot join costs >= 0.05 AUC in production": snap["production_auc"] <= pit["production_auc"] - 0.05,
        "feature definitions valid": not validate(),
        "online read p99 under 2 ms": r["online"]["p99_us"] < 2_000,
        "offline join >= 100,000 rows/s": r["offline_join"]["rows_per_s"] >= 100_000,
    }


def markdown(r: dict) -> str:
    g = gates(r)
    lab = r["label_rows"]
    ev = r["events"]
    lines = [
        "# Ledger benchmark",
        "",
        f"Six simulated months of a food-delivery app: {r['customers']:,} customers, {ev['orders']:,} orders, "
        f"{ev['sessions']:,} app sessions, {ev['tickets']:,} support tickets and {ev['daily_rollup']:,} nightly "
        f"rollup rows. Label: will the customer order in the next 7 days ({lab['positive_rate']:.0%} do). "
        f"Train on {lab['train']:,} weekly prediction times before day 113, test on {lab['test']:,} from day 120.",
        "",
        "Offline = scored with features built the same way as the training set. Production = scored with "
        "what the online store really served at each prediction time, replayed event by event.",
        "",
        "| Training set built with | Offline AUC | Production AUC | Gap | Test rows with features unlike served |",
        "|---|---|---|---|---|",
    ]
    for mode, m in r["methods"].items():
        lines.append(
            f"| {NAMES[mode]} | {m['offline_auc']:.4f} | {m['production_auc']:.4f} | {m['auc_gap']:+.4f} | "
            f"{m['rows_with_any_feature_differing_from_served']:.1%} |"
        )
    evm = r["methods"]["event_time"]["features_differing"]
    worst = sorted(evm.items(), key=lambda kv: -kv[1])[:4]
    lines += [
        "",
        "Where the event-time join goes wrong (share of test rows whose value differs from what was served): "
        + ", ".join(f"{k} {v:.1%}" for k, v in worst)
        + ".",
        "",
        "## Freshness (from available-at minus happened-at)",
        "",
        "| Source | Median delay | Worst delay |",
        "|---|---|---|",
    ]
    for name, f in r["freshness"].items():
        lines.append(f"| {name} | {f['median_hours']} h | {f['max_hours']} h |")
    oj, on = r["offline_join"], r["online"]
    lines += [
        "",
        "## Speed",
        "",
        f"- Offline point-in-time join: {oj['rows']:,} rows x 14 aggregates in {oj['seconds'] * 1000:.0f} ms "
        f"({oj['rows_per_s']:,} rows/s).",
        f"- Online reads: p50 {on['p50_us']} µs, p99 {on['p99_us']} µs over {on['reads']:,} reads, "
        f"with {on['events_ingested']:,} events ingested in availability order.",
        "",
        "## Gates",
        "",
    ]
    lines += [f"- {'PASS' if ok else 'FAIL'}: {name}" for name, ok in g.items()]
    return "\n".join(lines) + "\n"


def write(r: dict) -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "report.json").write_text(json.dumps(r, indent=2) + "\n")
    (ARTIFACTS / "report.md").write_text(markdown(r))


def load() -> dict:
    return json.loads((ARTIFACTS / "report.json").read_text())
