"""Ways to judge an uplift model when no one ever sees a customer's effect directly."""

from __future__ import annotations

import numpy as np

from lift.simulate import DISCOUNT, MARGIN, SEND_COST


def qini(score: np.ndarray, t: np.ndarray, y: np.ndarray, points: int = 50) -> dict:
    """Qini curve on held-out experiment data: incremental buyers if we treat the top k by score.

    Returns the curve and its area above the random-targeting line, normalised by the population size.
    """
    order = np.argsort(-score, kind="stable")
    t, y = t[order], y[order]
    n = len(y)
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    yt, yc = np.cumsum(y * t), np.cumsum(y * (1 - t))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = yt - np.where(nc > 0, yc * nt / nc, 0.0)
    q = np.concatenate([[0.0], q])
    xs = np.linspace(0, n, points + 1).astype(int)
    curve = q[xs]
    random = np.linspace(0, q[-1], points + 1)
    area = float(np.trapezoid(curve - random, xs / n) / n)
    return {"fraction": (xs / n).round(4).tolist(), "incremental": curve.round(2).tolist(), "qini": area}


def uplift_at(score, t, y, frac: float) -> float:
    """Observed effect (treated buy rate minus control buy rate) among the top `frac` by score."""
    k = max(int(len(score) * frac), 2)
    top = np.argsort(-score, kind="stable")[:k]
    tt, yy = t[top], y[top]
    if tt.sum() == 0 or (1 - tt).sum() == 0:
        return float("nan")
    return float(yy[tt == 1].mean() - yy[tt == 0].mean())


def decile_calibration(pred, t, y, bins: int = 10) -> dict:
    """Predicted vs observed uplift by decile of the prediction, with the Spearman rank correlation."""
    order = np.argsort(pred, kind="stable")
    groups = np.array_split(order, bins)
    predicted, observed = [], []
    for g in groups:
        tt, yy = t[g], y[g]
        predicted.append(float(pred[g].mean()))
        observed.append(float(yy[tt == 1].mean() - yy[tt == 0].mean()))
    rp = np.argsort(np.argsort(predicted))
    ro = np.argsort(np.argsort(observed))
    rho = float(np.corrcoef(rp, ro)[0, 1])
    return {"predicted": np.round(predicted, 4).tolist(), "observed": np.round(observed, 4).tolist(), "spearman": rho}


def profit_if_treated(p0, p1, basket) -> np.ndarray:
    """Expected extra profit from sending a coupon, from model probabilities."""
    return p1 * basket * (MARGIN - DISCOUNT) - SEND_COST - p0 * basket * MARGIN


def realised_profit(treat, t, y, basket, e) -> float:
    """Off-policy (IPW) estimate of profit per customer of a targeting rule, from randomised data.

    Only customers whose random assignment matches the rule's decision count, reweighted by how likely that
    assignment was. This is how you value a policy before you run it.
    """
    match = treat.astype(int) == t
    w = np.where(t == 1, 1 / e, 1 / (1 - e))
    value = np.where(t == 1, y * basket * (MARGIN - DISCOUNT) - SEND_COST, y * basket * MARGIN)
    return float(np.sum(match * w * value) / len(t))
