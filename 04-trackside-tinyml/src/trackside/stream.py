"""Turn per-window predictions on a continuous recording into events.

A real device classifies a one-second window every 250 ms. Single windows flicker, so a debouncer
opens a train event when 3 of the last 4 windows say "train" and closes it after 4 non-train windows
in a row (one second). This is the logic a level-crossing warning or a track-worker alarm would use.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .signals import CLASSES, FS, WINDOW, Event

HOP = FS // 4  # 250 ms between inferences
TRAIN = CLASSES.index("train")


def windows(stream: np.ndarray, hop: int = HOP) -> tuple[np.ndarray, np.ndarray]:
    """Slice a (T, A) recording into overlapping windows. Returns (windows, end time of each in s)."""
    starts = np.arange(0, len(stream) - WINDOW + 1, hop)
    wins = np.stack([stream[s : s + WINDOW] for s in starts])
    return wins, (starts + WINDOW) / FS


@dataclass
class Detection:
    start_s: float  # when the device raised the alarm (end of the window that triggered it)
    end_s: float  # when it cleared


def debounce(preds: np.ndarray, t_end: np.ndarray, on: int = 3, of: int = 4, off: int = 4) -> list[Detection]:
    events: list[Detection] = []
    active = False
    misses = 0
    start = 0.0
    for i, p in enumerate(preds):
        recent = preds[max(0, i - of + 1) : i + 1]
        if not active and int((recent == TRAIN).sum()) >= on:
            active, start, misses = True, float(t_end[i]), 0
        elif active:
            misses = 0 if p == TRAIN else misses + 1
            if misses >= off:
                events.append(Detection(start, float(t_end[i])))
                active = False
    if active:
        events.append(Detection(start, float(t_end[-1])))
    return events


def smoothed_timeline(preds: np.ndarray, t_end: np.ndarray, votes: int = 4) -> list[tuple[float, float, str]]:
    """Majority vote over the last few windows, merged into (start, end, label) segments for display."""
    labels = []
    for i in range(len(preds)):
        recent = preds[max(0, i - votes + 1) : i + 1]
        labels.append(int(np.bincount(recent, minlength=len(CLASSES)).argmax()))
    segments: list[tuple[float, float, str]] = []
    for i, lab in enumerate(labels):
        t0 = float(t_end[i] - HOP / FS)
        if segments and segments[-1][2] == CLASSES[lab]:
            segments[-1] = (segments[-1][0], float(t_end[i]), CLASSES[lab])
        else:
            segments.append((t0, float(t_end[i]), CLASSES[lab]))
    return segments


@dataclass
class EventScore:
    true_trains: int = 0
    detected: int = 0
    false_alarms: int = 0
    latencies: list[float] | None = None
    hours: float = 0.0

    @property
    def recall(self) -> float:
        return self.detected / self.true_trains if self.true_trains else 1.0

    @property
    def false_alarms_per_hour(self) -> float:
        return self.false_alarms / self.hours if self.hours else 0.0

    @property
    def median_latency_s(self) -> float:
        return float(np.median(self.latencies)) if self.latencies else float("nan")


def score(truth: list[Event], detections: list[Detection], seconds: float, acc: EventScore) -> EventScore:
    trains = [e for e in truth if e.label == "train"]
    acc.latencies = acc.latencies or []
    acc.true_trains += len(trains)
    acc.hours += seconds / 3600
    matched = set()
    for ev in trains:
        hits = [i for i, d in enumerate(detections) if d.start_s <= ev.end_s + 1.0 and d.end_s >= ev.start_s]
        if hits:
            acc.detected += 1
            matched.update(hits)
            acc.latencies.append(max(0.0, detections[hits[0]].start_s - ev.start_s))
    acc.false_alarms += len(detections) - len(matched)
    return acc


def evaluate_streams(
    classify: Callable[[np.ndarray], np.ndarray], n_streams: int, seconds: int, seed: int
) -> EventScore:
    from .signals import make_stream

    acc = EventScore()
    for i in range(n_streams):
        stream, truth = make_stream(seconds, seed + i)
        wins, t_end = windows(stream)
        score(truth, debounce(classify(wins), t_end), seconds, acc)
    return acc
