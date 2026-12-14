"""Calibrated intervals: conformalized quantile regression and adaptive conformal inference.

Quantile models are often over- or under-confident on new data. CQR (Romano et al. 2019) measures, on
recent forecasts whose outcomes are already known, how far the truth falls outside the model's interval,
and widens (or narrows) each side of the interval by exactly that much, which guarantees the target coverage when the
future looks like the calibration window. When it doesn't (a level shift), ACI (Gibbs and Candes 2021)
adjusts each series' miss rate online: every miss widens its next interval, every hit narrows it.
"""

from __future__ import annotations

import numpy as np


def scores(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Signed, scale-free distance outside the interval (negative when inside).

    Sales can't go below zero, so a lower bound already at zero can never be missed: only the upper side
    counts there. Without this, the many days with zero sales tie at a score of exactly 0 and the
    calibration quantile gets stuck on them.
    """
    below = np.where(lo > 0, lo - y, -np.inf)
    return np.maximum(below, y - hi) / scale


def cqr_margin(s: np.ndarray, alpha: float) -> float:
    n = len(s)
    k = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, k, method="higher"))


def apply(lo, hi, margin, scale):
    """Widen (or narrow) by margin x scale. A lower bound pinned at zero stays at zero, matching `scores`."""
    return np.where(lo > 0, np.maximum(lo - margin * scale, 0), 0.0), hi + margin * scale


def side_margins(lo, hi, y, scale, alpha: float) -> np.ndarray:
    """Asymmetric CQR: calibrate the lower and upper bounds separately, each to miss at most alpha / 2.

    Demand is skewed, so the model can be too cautious on one side and too bold on the other; one shared
    margin would fix the total miss rate while leaving the interval lopsided.
    """
    return np.array([cqr_margin((lo - y) / scale, alpha / 2), cqr_margin((y - hi) / scale, alpha / 2)])


def apply_sides(lo, hi, m, scale):
    m = np.asarray(m)
    return np.maximum(lo - m[..., 0] * scale, 0), hi + m[..., 1] * scale


class ACI:
    """Per-series adaptive miss rate over a fixed pool of calibration scores."""

    def __init__(self, cal_scores: np.ndarray, n_series: int, alpha: float, gamma: float = 0.02):
        self.s = np.sort(cal_scores)
        self.alpha = alpha
        self.gamma = gamma
        self.a = np.full(n_series, alpha)

    def margin(self, series: np.ndarray) -> np.ndarray:
        level = np.clip(1 - self.a[series], 0, 1)
        k = np.clip(np.ceil(level * (len(self.s) + 1)).astype(int) - 1, 0, len(self.s) - 1)
        m = self.s[k]
        return np.where(self.a[series] <= 0, self.s[-1] * 2, m)  # a <= 0: as wide as anything seen, doubled

    def update(self, series: np.ndarray, missed: np.ndarray) -> None:
        np.add.at(self.a, series, self.gamma * (self.alpha - missed.astype(float)))
