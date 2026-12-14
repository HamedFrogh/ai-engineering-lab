"""The cascade: the student answers when it is confident, the LLM answers the rest.

The threshold is chosen on a small human-audited set: the lowest confidence at which the cascade is
still at least as accurate as sending everything to the LLM (minus an optional tolerance). Lower
threshold means more traffic handled for free and more risk.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .student import Student
from .teacher import Teacher, online_cost


def choose_threshold(
    conf: np.ndarray, student_correct: np.ndarray, teacher_correct: np.ndarray, tolerance: float = 0.0
) -> float:
    """Lowest threshold whose cascade accuracy on the audit set is >= LLM-only accuracy - tolerance."""
    target = teacher_correct.mean() - tolerance
    best = 1.01  # never trust the student
    for t in np.unique(conf)[::-1]:  # from most to least confident
        keep = conf >= t
        if np.where(keep, student_correct, teacher_correct).mean() >= target:
            best = float(t)
    return best


def coverage_table(conf: np.ndarray, correct: np.ndarray, teacher_correct: np.ndarray, thresholds) -> list[dict]:
    rows = []
    for t in thresholds:
        keep = conf >= t
        acc = np.where(keep, correct, teacher_correct).mean()
        rows.append({"threshold": float(t), "coverage": float(keep.mean()), "accuracy": float(acc)})
    return rows


@dataclass
class Decision:
    text: str
    label: str
    confidence: float
    source: str  # "student", "teacher", or "unsure" (would escalate, but no LLM is configured)
    student_label: str


@dataclass
class Stats:
    requests: int = 0
    student: int = 0
    teacher: int = 0
    teacher_cost_usd: float = 0.0
    llm_only_cost_usd: float = 0.0
    student_seconds: float = 0.0

    def as_dict(self) -> dict:
        saved = 1 - self.teacher_cost_usd / self.llm_only_cost_usd if self.llm_only_cost_usd else 0.0
        return {
            "requests": self.requests,
            "answered_by_student": self.student,
            "escalated_to_llm": self.teacher,
            "coverage": self.student / self.requests if self.requests else 0.0,
            "llm_cost_usd": round(self.teacher_cost_usd, 6),
            "llm_only_cost_usd": round(self.llm_only_cost_usd, 6),
            "cost_saved": round(saved, 4),
            "student_ms_per_message": round(1000 * self.student_seconds / max(1, self.requests), 3),
        }


@dataclass
class Cascade:
    student: Student
    teacher: Teacher | None
    threshold: float
    stats: Stats = field(default_factory=Stats)

    def classify(self, texts: list[str]) -> list[Decision]:
        start = time.perf_counter()
        labels, conf = self.student.predict(texts)
        self.stats.student_seconds += time.perf_counter() - start
        decisions = [Decision(t, lab, float(c), "student", lab) for t, lab, c in zip(texts, labels, conf, strict=True)]
        unsure = [i for i, d in enumerate(decisions) if d.confidence < self.threshold]
        if unsure and self.teacher is not None:
            answers = self.teacher.label([texts[i] for i in unsure])
            for i, ans in zip(unsure, answers, strict=True):
                decisions[i].label = ans
                decisions[i].source = "teacher"
                self.stats.teacher_cost_usd += online_cost(texts[i])
        elif unsure:
            for i in unsure:
                decisions[i].source = "unsure"
        self.stats.requests += len(texts)
        self.stats.teacher += sum(d.source != "student" for d in decisions)
        self.stats.student += sum(d.source == "student" for d in decisions)
        self.stats.llm_only_cost_usd += sum(online_cost(t) for t in texts)
        return decisions
