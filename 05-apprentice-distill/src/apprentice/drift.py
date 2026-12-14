"""A week of production traffic with a product launch mid-week.

On launch day, customers start asking about virtual cards, disposable cards and Apple Pay / Google Pay:
five intents the student has never been trained on. Two alarms watch the traffic, and neither needs a
human label: the escalation rate rising well above its first-day baseline, and the LLM answering with
intents the student doesn't know. When either fires, the student is retrained overnight on everything
the LLM labelled, and recalibrated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import student as st
from .cascade import Cascade
from .data import Example
from .teacher import Teacher


@dataclass
class Day:
    day: int
    drifted: bool
    escalation_rate: float
    student_accuracy: float  # student alone, against the true labels
    cascade_accuracy: float  # what users got
    new_intent_rate: float  # share of traffic the LLM put in an intent the student doesn't know
    alert: bool
    retrained: bool


def simulate(
    student: st.Student,
    teacher: Teacher,
    threshold: float,
    traffic: list[list[Example]],
    drift_day: int,
    train_texts: list[str],
    train_labels: list[str],
    calib_texts: list[str],
    calib_labels: list[str],
    retrain: bool,
    alert_ratio: float = 1.5,
    new_intent_alert: float = 0.02,
) -> list[Day]:
    texts, labels = list(train_texts), list(train_labels)
    cal_t, cal_l = list(calib_texts), list(calib_labels)
    model = student
    baseline: float | None = None
    rng = np.random.default_rng(0)
    days = []
    for i, batch in enumerate(traffic):
        cascade = Cascade(model, teacher, threshold)
        decisions = cascade.classify([e.text for e in batch])
        esc = [d for d in decisions if d.source == "teacher"]
        rate = len(esc) / len(batch)
        baseline = rate if baseline is None else baseline
        pairs = list(zip(decisions, batch, strict=True))
        known = model.known()
        new_rate = sum(d.label not in known for d in esc) / len(batch)
        alert = rate > alert_ratio * baseline or new_rate >= new_intent_alert
        days.append(
            Day(
                day=i,
                drifted=i >= drift_day,
                escalation_rate=round(rate, 4),
                student_accuracy=round(float(np.mean([d.student_label == e.label for d, e in pairs])), 4),
                cascade_accuracy=round(float(np.mean([d.label == e.label for d, e in pairs])), 4),
                new_intent_rate=round(new_rate, 4),
                alert=bool(alert),
                retrained=bool(alert and retrain),
            )
        )
        # Everything the LLM labelled today is free training data for tonight.
        for d in esc:
            if rng.random() < 0.2:
                cal_t.append(d.text)
                cal_l.append(d.label)
            else:
                texts.append(d.text)
                labels.append(d.label)
        if alert and retrain:
            model = st.train(texts, labels)
            model.calibrate(cal_t, cal_l)
    return days
