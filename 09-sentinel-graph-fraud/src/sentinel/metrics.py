"""Ranking metrics for rare-event detection, and the dollar view a fraud team actually uses."""

from __future__ import annotations

import numpy as np


def pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision: the area under the precision-recall curve."""
    order = np.argsort(-s, kind="stable")
    y = y[order]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(1, y.sum()))


def recall_at_fpr(y: np.ndarray, s: np.ndarray, fpr: float = 0.01) -> float:
    neg = np.sort(s[y == 0])[::-1]
    k = int(np.floor(fpr * len(neg)))
    thr = neg[k] if k < len(neg) else -np.inf
    return float((s[y == 1] > thr).mean())


def recall_at_review_budget(y: np.ndarray, s: np.ndarray, budget: int) -> float:
    """Analysts can review ``budget`` accounts: what share of the fraud is in the top ``budget``?"""
    top = np.argsort(-s, kind="stable")[:budget]
    return float(y[top].sum() / max(1, y.sum()))
