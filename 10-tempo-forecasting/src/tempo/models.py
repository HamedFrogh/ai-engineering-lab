"""Forecasters: two classic baselines and a global gradient-boosted quantile model."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from . import features as F

QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)


def seasonal_naive(y: np.ndarray, d: int, horizon: int = F.HORIZON) -> np.ndarray:
    """Tomorrow looks like the same weekday last week. (series, horizon)."""
    return np.stack([y[:, d - 7 + ((h - 1) % 7) + 1] for h in range(1, horizon + 1)], 1)


def seasonal_mean(y: np.ndarray, d: int, horizon: int = F.HORIZON) -> np.ndarray:
    """Mean of the same weekday over the last four weeks."""
    out = []
    for h in range(1, horizon + 1):
        t = d + h
        days = [t - 7 * k for k in range(1, 9) if t - 7 * k <= d][:4]
        out.append(y[:, days].mean(1))
    return np.stack(out, 1)


class GlobalQuantile:
    """One gradient-boosted model per quantile, shared by every series and horizon (scaled targets).

    Sales are counts with many exact zeros, and quantile regression on such data gets stuck: about a fifth
    of the targets are 0, the low quantiles start at 0 and never move. So the model learns the quantiles of
    jittered sales, z = y + U(0, 1), which are continuous, and maps them back to counts with
    Q_y = ceil(Q_z - 1) (Machado and Santos Silva, 2005).
    """

    def __init__(self, quantiles=QUANTILES, max_iter: int = 250, seed: int = 0):
        self.quantiles = quantiles
        self.seed = seed
        self.models = {
            q: HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=max_iter,
                learning_rate=0.08,
                max_leaf_nodes=31,
                categorical_features=[F.NAMES.index("category")],
                random_state=seed,
                early_stopping=False,  # fixed rounds: the same model every run
            )
            for q in quantiles
        }

    def fit(self, X: np.ndarray, t: np.ndarray) -> GlobalQuantile:
        ok = ~np.isnan(t)
        scale = np.exp(X[ok, F.NAMES.index("log_scale")])
        z = t[ok] + np.random.default_rng(self.seed).uniform(0, 1, ok.sum()) / scale
        for m in self.models.values():
            m.fit(X[ok], z)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """(rows, quantiles) in units, never negative, and sorted so quantiles do not cross."""
        return np.maximum(np.ceil(self.predict_z(X) - 1), 0)

    def predict_z(self, X: np.ndarray) -> np.ndarray:
        """Quantiles of jittered sales y + U(0, 1): continuous, which is what interval calibration needs."""
        scale = np.exp(X[:, F.NAMES.index("log_scale")])
        z = np.column_stack([self.models[q].predict(X) for q in self.quantiles]) * scale[:, None]
        return np.sort(np.maximum(z, 0), axis=1)


def quantile_at(qs: tuple, preds: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Interpolate each row's forecast distribution at its own probability level."""
    qs = np.asarray(qs)
    level = np.clip(level, qs[0], qs[-1])
    j = np.clip(np.searchsorted(qs, level) - 1, 0, len(qs) - 2)
    lo, hi = qs[j], qs[j + 1]
    w = (level - lo) / (hi - lo)
    r = np.arange(len(preds))
    return preds[r, j] * (1 - w) + preds[r, j + 1] * w
