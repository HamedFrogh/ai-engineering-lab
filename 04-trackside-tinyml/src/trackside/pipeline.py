"""The end-to-end build: data -> float model -> int8 model -> C code -> parity and event checks -> report.

Every number in the README comes from this function, and CI fails if any gate is missed.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import cbuild, export, quant
from .model import Params, TrainConfig, predict, to_float_input, train
from .signals import CLASSES, make_dataset
from .stream import evaluate_streams

PROJECT = Path(__file__).resolve().parents[2]
C_DIR = PROJECT / "c"
MODEL_DIR = C_DIR / "model"  # generated model data, kept apart so a fresh build never picks it up
ARTIFACTS = PROJECT / "artifacts"

# Gates: the build fails if any of these is missed.
GATES = {
    "float_accuracy_min": 0.94,
    "int8_accuracy_drop_max": 0.015,
    "c_parity_min": 1.0,
    "flash_bytes_max": 2048,
    "ram_bytes_max": 1024,
    "train_event_recall_min": 0.95,
    "false_alarms_per_hour_max": 6.0,
}

CYCLES_PER_MAC_ESTIMATE = 8  # scalar Cortex-M0+ inner loop: two loads, multiply, add, loop overhead
CLOCK_HZ_ESTIMATE = 125_000_000  # RP2040 default clock


@dataclass
class BuildConfig:
    train_per_class: int = 1500
    val_per_class: int = 300
    calib_per_class: int = 100
    test_per_class: int = 500
    streams: int = 30
    stream_seconds: int = 120
    train: TrainConfig = field(default_factory=TrainConfig)


def confusion(y: np.ndarray, pred: np.ndarray) -> list[list[int]]:
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for a, b in zip(y, pred, strict=True):
        cm[a, b] += 1
    return cm.tolist()


def per_class_recall(cm: list[list[int]]) -> dict[str, float]:
    return {name: row[i] / max(1, sum(row)) for i, (name, row) in enumerate(zip(CLASSES, cm, strict=True))}


def run(cfg: BuildConfig, out: Path, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    log("1/6 generating data")
    tr = make_dataset(cfg.train_per_class, seed=101)
    va = make_dataset(cfg.val_per_class, seed=202)
    ca = make_dataset(cfg.calib_per_class, seed=303)
    te = make_dataset(cfg.test_per_class, seed=404)

    log("2/6 training the float model")
    params, hist = train(to_float_input(tr.x), tr.y, to_float_input(va.x), va.y, cfg.train, log=log)
    np.savez(out / "model_float.npz", **params.as_dict())
    float_pred = predict(params, to_float_input(te.x))

    log("3/6 quantizing to int8")
    q = quant.quantize(params, ca.x)
    quant.save(q, out / "model_int8.npz")
    int8_pred = q.predict(te.x)
    ref_logits = q.logits_int8(te.x)

    log("4/6 exporting C and compiling the engine")
    model_dir = out / "c"
    export.write(q, model_dir)
    binary = cbuild.build(C_DIR, model_dir, out / "trackside_host")
    c_pred, c_logits = cbuild.run(binary, te.x)
    arena = cbuild.arena_bytes(binary)

    log("5/6 evaluating the streaming detector")
    events = evaluate_streams(q.predict, cfg.streams, cfg.stream_seconds, seed=505)

    log("6/6 writing the report")
    float_acc = float((float_pred == te.y).mean())
    int8_acc = float((int8_pred == te.y).mean())
    macs = quant.macs()
    report = {
        "params": params.count(),
        "dead_filters": {"conv1": quant.dead_filters(params.w1), "conv2": quant.dead_filters(params.w2)},
        "macs": macs,
        "flash_bytes": q.flash_bytes(),
        "ram_bytes": arena,
        "latency_ms_estimate": round(macs * CYCLES_PER_MAC_ESTIMATE / CLOCK_HZ_ESTIMATE * 1000, 2),
        "float_accuracy": round(float_acc, 4),
        "int8_accuracy": round(int8_acc, 4),
        "int8_agreement_with_float": round(float((int8_pred == float_pred).mean()), 4),
        "c_logit_parity": round(float((c_logits == ref_logits).all(axis=1).mean()), 4),
        "c_prediction_parity": round(float((c_pred == int8_pred).mean()), 4),
        "test_windows": len(te.y),
        "confusion_int8": confusion(te.y, int8_pred),
        "recall_int8": {k: round(v, 4) for k, v in per_class_recall(confusion(te.y, int8_pred)).items()},
        "events": {
            "streams": cfg.streams,
            "hours": round(events.hours, 2),
            "true_trains": events.true_trains,
            "detected": events.detected,
            "recall": round(events.recall, 4),
            "false_alarms": events.false_alarms,
            "false_alarms_per_hour": round(events.false_alarms_per_hour, 2),
            "median_latency_s": round(events.median_latency_s, 2),
        },
        "val_accuracy_by_epoch": [round(a, 4) for a in hist.val_acc],
        "config": asdict(cfg),
    }
    report["gates"] = check_gates(report)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "report.md").write_text(render_markdown(report))
    return report


def check_gates(r: dict) -> dict[str, dict]:
    checks = {
        "float_accuracy_min": (r["float_accuracy"], r["float_accuracy"] >= GATES["float_accuracy_min"]),
        "int8_accuracy_drop_max": (
            round(r["float_accuracy"] - r["int8_accuracy"], 4),
            r["float_accuracy"] - r["int8_accuracy"] <= GATES["int8_accuracy_drop_max"],
        ),
        "c_parity_min": (r["c_logit_parity"], r["c_logit_parity"] >= GATES["c_parity_min"]),
        "flash_bytes_max": (r["flash_bytes"], r["flash_bytes"] <= GATES["flash_bytes_max"]),
        "ram_bytes_max": (r["ram_bytes"], r["ram_bytes"] <= GATES["ram_bytes_max"]),
        "train_event_recall_min": (r["events"]["recall"], r["events"]["recall"] >= GATES["train_event_recall_min"]),
        "false_alarms_per_hour_max": (
            r["events"]["false_alarms_per_hour"],
            r["events"]["false_alarms_per_hour"] <= GATES["false_alarms_per_hour_max"],
        ),
    }
    return {k: {"value": v, "limit": GATES[k], "passed": bool(ok)} for k, (v, ok) in checks.items()}


def render_markdown(r: dict) -> str:
    ev = r["events"]
    lines = [
        "# Trackside build report",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Parameters | {r['params']} |",
        f"| Multiply-accumulates per inference | {r['macs']:,} |",
        f"| Flash (weights, biases, multipliers) | {r['flash_bytes']:,} bytes |",
        f"| RAM (activation arena) | {r['ram_bytes']:,} bytes |",
        f"| Latency estimate (not measured) | {r['latency_ms_estimate']} ms at 125 MHz |",
        f"| Float accuracy | {r['float_accuracy']:.2%} |",
        f"| Int8 accuracy | {r['int8_accuracy']:.2%} |",
        f"| Int8 agrees with float | {r['int8_agreement_with_float']:.2%} |",
        f"| C engine logits identical to Python int8 reference | {r['c_logit_parity']:.2%} of {r['test_windows']} |",
        f"| Train events detected | {ev['detected']}/{ev['true_trains']} ({ev['recall']:.1%}) |",
        f"| False train alarms | {ev['false_alarms']} in {ev['hours']} h ({ev['false_alarms_per_hour']}/h) |",
        f"| Median alarm delay after a train starts | {ev['median_latency_s']} s |",
        "",
        "Per-class recall (int8): " + ", ".join(f"{k} {v:.1%}" for k, v in r["recall_int8"].items()),
        "",
        "Confusion matrix (int8, rows = truth, columns = predicted):",
        "",
        "| | " + " | ".join(CLASSES) + " |",
        "|---" * (len(CLASSES) + 1) + "|",
    ]
    for name, row in zip(CLASSES, r["confusion_int8"], strict=True):
        lines.append(f"| **{name}** | " + " | ".join(str(v) for v in row) + " |")
    lines += ["", "## Gates", "", "| Gate | Value | Limit | |", "|---|---|---|---|"]
    for name, g in r["gates"].items():
        lines.append(f"| {name} | {g['value']} | {g['limit']} | {'pass' if g['passed'] else 'FAIL'} |")
    return "\n".join(lines) + "\n"


def ship(out: Path) -> None:
    """Copy a passing build into the committed locations (artifacts/ and c/model/)."""
    MODEL_DIR.mkdir(exist_ok=True)
    ARTIFACTS.mkdir(exist_ok=True)
    for name in ("model_int8.npz", "model_float.npz", "report.json", "report.md"):
        shutil.copy(out / name, ARTIFACTS / name)
    for name in ("model_data.h", "model_data.c"):
        shutil.copy(out / "c" / name, MODEL_DIR / name)


def load_shipped() -> tuple[quant.QuantModel, Params]:
    q = quant.load(ARTIFACTS / "model_int8.npz")
    p = Params.from_dict(np.load(ARTIFACTS / "model_float.npz"))
    return q, p
