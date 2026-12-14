"""End to end: label with the LLM, distill, calibrate, pick the cascade threshold, simulate drift, report.

Every number in the README comes from ``run``; CI runs it and fails if a gate is missed.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import active, cascade, drift, student
from .data import labels as intent_names
from .data import load, make_splits
from .teacher import Teacher, from_env, neighbours, online_cost

PROJECT = Path(__file__).resolve().parents[2]
ARTIFACTS = PROJECT / "artifacts"

GATES = {
    "cascade_accuracy_vs_llm_min": -0.005,  # cascade may be at most 0.5 pt below the LLM alone
    "llm_calls_saved_min": 0.5,
    "ece_after_max": 0.05,
    "active_learning_gain_min": 0.0,
    "drift_alert_lag_days_max": 1,
    "drift_retraining_gain_min": 0.02,
}


@dataclass
class Config:
    pool: int = 5000
    val: int = 600
    budget: int = 2000
    step: int = 250
    tolerance: float = 0.0  # how much accuracy below the LLM alone the cascade may give up
    drift_days: int = 7
    drift_day: int = 3
    per_day: int = 500
    seed: int = 11


def run(cfg: Config, out: Path, cache: Path | None = None, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    log("1/6 loading Banking77 and splitting it into pool, validation, test and a week of traffic")
    sp = make_splits(cfg.pool, cfg.val, cfg.drift_days, cfg.per_day, cfg.drift_day, cfg.seed)
    pool, val, test, traffic = sp.pool, sp.val, sp.test, sp.traffic
    everything = list(load("train")) + list(load("test"))
    teacher: Teacher = from_env(
        oracle={e.text: e.label for e in everything},
        confusions=neighbours(load("train")),
        cache_path=cache,
    )
    log(f"   teacher: {teacher.name}")

    names = intent_names()
    test_texts = [e.text for e in test]
    y_test = np.array([names.index(e.label) for e in test])

    log("2/6 measuring the teacher on the human-labelled test set")
    teacher_test = teacher.label(test_texts)
    teacher_correct = np.array([a == e.label for a, e in zip(teacher_test, test, strict=True)])

    def evaluate(model: student.Student) -> float:
        return float((model.proba(test_texts).argmax(axis=1) == y_test).mean())

    log("3/6 active learning vs random labelling")
    pool_texts = [e.text for e in pool]
    model, curve_al, texts, labels = active.learn(pool_texts, teacher, cfg.budget, cfg.step, "uncertainty", evaluate)
    _, curve_rand, _, _ = active.learn(pool_texts, teacher, cfg.budget, cfg.step, "random", evaluate)

    log("4/6 calibrating on the human-audited set")
    val_texts = [e.text for e in val]
    val_gold = [e.label for e in val]
    ece_before = student.expected_calibration_error(model.proba(test_texts), y_test)
    model.calibrate(val_texts, val_gold)
    probs = model.proba(test_texts)
    ece_after = student.expected_calibration_error(probs, y_test)

    log("5/6 choosing the cascade threshold")
    val_teacher = teacher.label(val_texts)
    val_pred, val_conf = model.predict(val_texts)
    threshold = cascade.choose_threshold(
        val_conf,
        np.array([p == g for p, g in zip(val_pred, val_gold, strict=True)]),
        np.array([t == g for t, g in zip(val_teacher, val_gold, strict=True)]),
        cfg.tolerance,
    )
    conf = probs.max(axis=1)
    student_correct = probs.argmax(axis=1) == y_test
    keep = conf >= threshold
    cascade_correct = np.where(keep, student_correct, teacher_correct)
    start = time.perf_counter()
    model.predict(test_texts)
    student_ms = 1000 * (time.perf_counter() - start) / len(test_texts)
    llm_cost = float(np.mean([online_cost(t) for t in test_texts]))
    table = cascade.coverage_table(conf, student_correct, teacher_correct, [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01])

    log("6/6 simulating a week with a product launch")
    kwargs = {
        "teacher": teacher,
        "threshold": threshold,
        "traffic": traffic,
        "drift_day": cfg.drift_day,
        "train_texts": texts,
        "train_labels": labels,
        "calib_texts": val_texts,
        "calib_labels": val_gold,
    }
    week = drift.simulate(model, retrain=True, **kwargs)
    week_static = drift.simulate(model, retrain=False, **kwargs)

    model.save(out / "student.npz")
    size_kb = (out / "student.npz").stat().st_size / 1024
    labelling_cost = len(texts) * float(np.mean([online_cost(t) for t in texts]))
    budgets = [r.labels for r in curve_al]
    gain_at = budgets[len(budgets) // 2 - 1]
    report = {
        "teacher": teacher.name,
        "intents": len(names) - len(set(names) - {e.label for e in test}),
        "test_messages": len(test),
        "labels_bought": len(texts),
        "labelling_cost_usd": round(labelling_cost, 4),
        "teacher_accuracy": round(float(teacher_correct.mean()), 4),
        "student_accuracy": round(float(student_correct.mean()), 4),
        "threshold": round(threshold, 4),
        "coverage": round(float(keep.mean()), 4),
        "cascade_accuracy": round(float(cascade_correct.mean()), 4),
        "student_accuracy_on_kept": round(float(student_correct[keep].mean()), 4) if keep.any() else None,
        "llm_calls_saved": round(float(keep.mean()), 4),
        "cost_per_million_llm_only_usd": round(llm_cost * 1e6, 2),
        "cost_per_million_cascade_usd": round(llm_cost * 1e6 * float(1 - keep.mean()), 2),
        "student_ms_per_message": round(student_ms, 3),
        "student_size_kb": round(size_kb, 1),
        "ece_before": round(ece_before, 4),
        "ece_after": round(ece_after, 4),
        "temperature": round(model.temperature, 3),
        "coverage_table": [{k: round(v, 4) for k, v in row.items()} for row in table],
        "learning_curve": [
            {"labels": a.labels, "uncertainty": round(a.accuracy, 4), "random": round(b.accuracy, 4)}
            for a, b in zip(curve_al, curve_rand, strict=True)
        ],
        "active_learning_gain_at": gain_at,
        "week": [asdict(d) for d in week],
        "week_without_retraining": [asdict(d) for d in week_static],
        "config": asdict(cfg),
    }
    report["gates"] = check_gates(report)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "report.md").write_text(render_markdown(report))
    return report


def check_gates(r: dict) -> dict:
    curve = {row["labels"]: row for row in r["learning_curve"]}
    gain = curve[r["active_learning_gain_at"]]["uncertainty"] - curve[r["active_learning_gain_at"]]["random"]
    drift_day = r["config"]["drift_day"]
    alerts = [d["day"] for d in r["week"] if d["alert"]]
    lag = alerts[0] - drift_day if alerts and alerts[0] >= drift_day else 99  # 99: missed, or a false alarm first
    after = [d for d in r["week"] if d["day"] > drift_day]
    after_static = [d for d in r["week_without_retraining"] if d["day"] > drift_day]
    gain_drift = np.mean([d["cascade_accuracy"] for d in after]) - np.mean(
        [d["cascade_accuracy"] for d in after_static]
    )
    checks = {
        "cascade_accuracy_vs_llm_min": round(r["cascade_accuracy"] - r["teacher_accuracy"], 4),
        "llm_calls_saved_min": r["llm_calls_saved"],
        "ece_after_max": r["ece_after"],
        "active_learning_gain_min": round(gain, 4),
        "drift_alert_lag_days_max": lag,
        "drift_retraining_gain_min": round(float(gain_drift), 4),
    }
    out = {}
    for name, value in checks.items():
        limit = GATES[name]
        ok = value <= limit if name.endswith("_max") else value >= limit
        out[name] = {"value": value, "limit": limit, "passed": bool(ok)}
    return out


def render_markdown(r: dict) -> str:
    lines = [
        "# Apprentice distillation report",
        "",
        f"Teacher: `{r['teacher']}`. Student trained on {r['labels_bought']} teacher labels "
        f"(about ${r['labelling_cost_usd']} of LLM calls).",
        "",
        f"Evaluated on {r['test_messages']:,} human-labelled Banking77 test messages ({r['intents']} intents).",
        "",
        "| | Accuracy | LLM calls | Cost per 1M messages |",
        "|---|---|---|---|",
        f"| LLM only | {r['teacher_accuracy']:.2%} | 100% | ${r['cost_per_million_llm_only_usd']:,.2f} |",
        f"| Student only | {r['student_accuracy']:.2%} | 0% | $0 |",
        f"| Cascade (threshold {r['threshold']}) | {r['cascade_accuracy']:.2%} | "
        f"{1 - r['coverage']:.1%} | ${r['cost_per_million_cascade_usd']:,.2f} |",
        "",
        f"Student: {r['student_size_kb']} KB on disk, {r['student_ms_per_message']} ms per message on CPU. "
        f"Calibration error (ECE) {r['ece_before']:.3f} before temperature scaling, {r['ece_after']:.3f} after "
        f"(T = {r['temperature']}).",
        "",
        "## Accuracy vs coverage",
        "",
        "| Threshold | Handled by student | Accuracy |",
        "|---|---|---|",
    ]
    for row in r["coverage_table"]:
        lines.append(f"| {row['threshold']} | {row['coverage']:.1%} | {row['accuracy']:.2%} |")
    lines += [
        "",
        "## Learning curve (student accuracy by labels bought)",
        "",
        "| Labels | Uncertainty sampling | Random |",
        "|---|---|---|",
    ]
    for row in r["learning_curve"]:
        lines.append(f"| {row['labels']} | {row['uncertainty']:.2%} | {row['random']:.2%} |")
    lines += [
        "",
        "## A week with a product launch on day 3 (virtual cards, Apple Pay and Google Pay)",
        "",
        "| Day | Escalated | New intents seen | Student accuracy | Cascade accuracy | Alert | Retrained | "
        "Cascade accuracy without retraining |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for d, s in zip(r["week"], r["week_without_retraining"], strict=True):
        lines.append(
            f"| {d['day']}{' (launch)' if d['day'] == r['config']['drift_day'] else ''} | {d['escalation_rate']:.1%} | "
            f"{d['new_intent_rate']:.1%} | {d['student_accuracy']:.2%} | {d['cascade_accuracy']:.2%} | "
            f"{'yes' if d['alert'] else ''} | {'yes' if d['retrained'] else ''} | {s['cascade_accuracy']:.2%} |"
        )
    lines += ["", "## Gates", "", "| Gate | Value | Limit | |", "|---|---|---|---|"]
    for name, g in r["gates"].items():
        lines.append(f"| {name} | {g['value']} | {g['limit']} | {'pass' if g['passed'] else 'FAIL'} |")
    return "\n".join(lines) + "\n"


def ship(out: Path) -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    for name in ("student.npz", "report.json", "report.md"):
        shutil.copy(out / name, ARTIFACTS / name)


def shipped_threshold() -> float:
    return float(json.loads((ARTIFACTS / "report.json").read_text())["threshold"])
