"""Uplift learners: estimate tau(x) = P(buy | coupon, x) - P(buy | no coupon, x) from a randomised pilot.

All learners use gradient-boosted trees (scikit-learn HistGradientBoosting) so the comparison is about the
meta-learner, not the base model.
- response: the classic "propensity to buy" model, trained on everyone; not an uplift model at all,
- s_learner: one model with the treatment flag as a feature,
- t_learner: one model per arm,
- x_learner: imputed effects per arm, blended by the propensity (Kunzel et al., 2019),
- dr_learner: doubly robust pseudo-outcomes with cross-fitting, regressed on x (Kennedy, 2020).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

LEARNERS = ["response", "s_learner", "t_learner", "x_learner", "dr_learner"]
CLIP = 0.02


def _clf(seed: int):
    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=24,
        l2_regularization=1.0,
        min_samples_leaf=60,
        random_state=seed,
    )


def _reg(seed: int):
    return HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=24,
        l2_regularization=1.0,
        min_samples_leaf=80,
        random_state=seed,
    )


@dataclass
class Uplift:
    """A fitted learner. predict() returns (uplift, p_buy_without, p_buy_with) where available."""

    name: str
    models: dict = field(default_factory=dict)

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = self.models
        if self.name == "response":
            p = m["all"].predict_proba(x)[:, 1]
            return p, p, p  # a response model ranks by how likely someone is to buy, which it calls "score"
        if self.name == "s_learner":
            p0 = m["s"].predict_proba(np.column_stack([x, np.zeros(len(x))]))[:, 1]
            p1 = m["s"].predict_proba(np.column_stack([x, np.ones(len(x))]))[:, 1]
            return p1 - p0, p0, p1
        p0 = m["m0"].predict_proba(x)[:, 1]
        p1 = m["m1"].predict_proba(x)[:, 1]
        if self.name == "t_learner":
            return p1 - p0, p0, p1
        if self.name == "x_learner":
            e = m["e"]
            tau = e * m["tau0"].predict(x) + (1 - e) * m["tau1"].predict(x)
        else:
            tau = m["tau"].predict(x)
        # Keep the arm probabilities consistent with the effect estimate for the profit maths.
        mid = (p0 + p1) / 2
        q0 = np.clip(mid - tau / 2, 0, 1)
        q1 = np.clip(mid + tau / 2, 0, 1)
        return tau, q0, q1


def fit(name: str, x: np.ndarray, t: np.ndarray, y: np.ndarray, e: np.ndarray, seed: int = 0) -> Uplift:
    if name not in LEARNERS:
        raise ValueError(f"unknown learner {name!r}")
    u = Uplift(name)
    if name == "response":
        u.models["all"] = _clf(seed).fit(x, y)
        return u
    if name == "s_learner":
        u.models["s"] = _clf(seed).fit(np.column_stack([x, t]), y)
        return u
    u.models["m0"] = _clf(seed).fit(x[t == 0], y[t == 0])
    u.models["m1"] = _clf(seed + 1).fit(x[t == 1], y[t == 1])
    if name == "x_learner":
        d1 = y[t == 1] - u.models["m0"].predict_proba(x[t == 1])[:, 1]
        d0 = u.models["m1"].predict_proba(x[t == 0])[:, 1] - y[t == 0]
        u.models["tau1"] = _reg(seed + 2).fit(x[t == 1], d1)
        u.models["tau0"] = _reg(seed + 3).fit(x[t == 0], d0)
        u.models["e"] = float(np.mean(t))
    elif name == "dr_learner":
        u.models["tau"] = _reg(seed + 4).fit(x, dr_pseudo_outcomes(x, t, y, e, seed=seed))
    return u


def dr_pseudo_outcomes(x, t, y, e, folds: int = 2, seed: int = 0) -> np.ndarray:
    """Doubly robust scores with cross-fitting: each row's outcome models never saw that row."""
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, folds, len(y))
    psi = np.zeros(len(y))
    e = np.clip(e, CLIP, 1 - CLIP)
    for k in range(folds):
        tr, te = fold != k, fold == k
        m0 = _clf(seed + 10 + k).fit(x[tr & (t == 0)], y[tr & (t == 0)]).predict_proba(x[te])[:, 1]
        m1 = _clf(seed + 20 + k).fit(x[tr & (t == 1)], y[tr & (t == 1)]).predict_proba(x[te])[:, 1]
        tt, yy, ee = t[te], y[te], e[te]
        psi[te] = m1 - m0 + tt * (yy - m1) / ee - (1 - tt) * (yy - m0) / (1 - ee)
    return psi


def ate_estimates(x, t, y, e, seed: int = 0) -> dict:
    """Average effect three ways, each with a standard error: naive difference, IPW and doubly robust."""
    n = len(y)
    e = np.clip(e, CLIP, 1 - CLIP)
    y1, y0 = y[t == 1], y[t == 0]
    naive = y1.mean() - y0.mean()
    naive_se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    ipw_i = t * y / e - (1 - t) * y / (1 - e)
    dr_i = dr_pseudo_outcomes(x, t, y, e, seed=seed)
    return {
        "naive": {"ate": float(naive), "se": float(naive_se)},
        "ipw": {"ate": float(ipw_i.mean()), "se": float(ipw_i.std(ddof=1) / np.sqrt(n))},
        "dr": {"ate": float(dr_i.mean()), "se": float(dr_i.std(ddof=1) / np.sqrt(n))},
    }


def estimate_propensity(x, t, seed: int = 0) -> np.ndarray:
    """Out-of-fold propensity scores for an observational log (who did marketing send coupons to?)."""
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, 2, len(t))
    e = np.zeros(len(t))
    for k in range(2):
        m = _clf(seed + 30 + k).fit(x[fold != k], t[fold != k])
        e[fold == k] = m.predict_proba(x[fold == k])[:, 1]
    return e
