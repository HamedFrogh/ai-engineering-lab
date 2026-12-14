"""The deployable forecaster: train on all history, calibrate on the latest weeks, forecast from today.

It answers two questions a planner asks: how many will we sell each day for the next four weeks (with an
honest range), and how many should we order now given the price, the unit cost and what is on the shelf.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from . import conformal as C
from . import features as F
from . import models as M
from .simulate import Panel, simulate

H = F.HORIZON
LEVELS = {80: (0.1, 0.9), 95: (0.05, 0.95)}


class Forecaster:
    def __init__(self, panel: Panel, model: M.GlobalQuantile, margins: dict[int, np.ndarray]):
        self.p = panel
        self.model = model
        self.margins = margins
        self.origin = panel.y.shape[1] - 1

    @classmethod
    def fit(cls, panel: Panel | None = None, every: int = 7, max_iter: int = 150) -> Forecaster:
        p = panel or simulate()
        last = p.y.shape[1] - 1
        calib = [last - H - 7 * k for k in range(8)][::-1]
        train = list(range(119, calib[0] - H, every))
        X, t, _ = F.rows(p, train)
        model = M.GlobalQuantile(max_iter=max_iter).fit(X, t)
        Xc, _, ic = F.rows(p, calib)
        yz = p.y + np.random.default_rng(7).uniform(0, 1, p.y.shape)  # see backtest.py on jittering
        yc = yz[ic[:, 0], ic[:, 1] + ic[:, 2]]
        sc = np.exp(Xc[:, F.NAMES.index("log_scale")])
        pc = model.predict_z(Xc)
        week = (ic[:, 2] - 1) // 7
        qs = list(M.QUANTILES)
        margins = {}
        for lv, (a, b) in LEVELS.items():
            ia, ib = qs.index(a), qs.index(b)
            margins[lv] = np.array(
                [
                    C.side_margins(pc[week == w, ia], pc[week == w, ib], yc[week == w], sc[week == w], 1 - lv / 100)
                    for w in range(4)
                ]
            )
        return cls(p, model, margins)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> Forecaster:
        with open(path, "rb") as f:  # only ever our own file, written by `tempo train`
            return pickle.load(f)

    def series_id(self, store: int, product: int) -> int:
        hit = np.where((self.p.store == store) & (self.p.product == product))[0]
        if not len(hit):
            raise KeyError(f"no series for store {store}, product {product}")
        return int(hit[0])

    def forecast(self, series: int, horizon: int = H, level: int = 80) -> dict:
        X, _, _ = F.rows(self.p, [self.origin], horizon, np.array([series]))
        q = self.model.predict(X)
        sc = np.exp(X[:, F.NAMES.index("log_scale")])
        a, b = (list(M.QUANTILES).index(v) for v in LEVELS[level])
        mg = np.array(self.margins[level])[(np.arange(horizon)) // 7]
        qz = self.model.predict_z(X)
        lo_z, hi_z = C.apply_sides(qz[:, a], qz[:, b], mg, sc)
        lo, hi = np.maximum(np.ceil(lo_z - 1), 0), np.maximum(np.ceil(hi_z - 1), 0)  # back to whole units
        med = q[:, list(M.QUANTILES).index(0.5)]
        return {"quantiles": q, "lo": np.minimum(lo, med), "hi": np.maximum(hi, med), "median": med}

    def order(
        self,
        series: int,
        days: int = 7,
        on_hand: float = 0.0,
        price: float | None = None,
        unit_cost: float | None = None,
        samples: int = 4000,
        seed: int = 0,
    ) -> dict:
        """Newsvendor: stock the critical-ratio quantile of total demand over the next `days`."""
        price = float(self.p.price[series] if price is None else price)
        unit_cost = float(self.p.unit_cost[series] if unit_cost is None else unit_cost)
        if not 0 < unit_cost < price:
            raise ValueError("unit_cost must be above 0 and below price")
        cr = (price - unit_cost) / price
        q = self.forecast(series, days)["quantiles"]
        rng = np.random.default_rng(seed)
        u = rng.uniform(M.QUANTILES[0], M.QUANTILES[-1], (samples, days))
        draws = np.stack(
            [M.quantile_at(M.QUANTILES, np.repeat(q[h : h + 1], samples, 0), u[:, h]) for h in range(days)], 1
        )  # days treated as independent (see README limits)
        total = draws.sum(1)
        target = float(np.quantile(total, cr))
        return {
            "critical_ratio": cr,
            "expected_demand": float(total.mean()),
            "stock_target": target,
            "order": max(0.0, float(np.ceil(target - on_hand))),
            "price": price,
            "unit_cost": unit_cost,
        }
