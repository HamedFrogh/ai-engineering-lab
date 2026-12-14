"""Rolling-origin backtest: train on the past, calibrate on the recent past, test on the last six months.

|---- training origins (weekly) ----|-- calibration --|------- test origins (weekly) -------|
                                     8 origins whose    22 origins, each forecasting the next
                                     outcomes are known  28 days with 7 quantiles
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import conformal as C
from . import features as F
from . import models as M
from .simulate import DAYS, Panel, simulate

TEST_DAYS = 182
H = F.HORIZON


@dataclass
class Plan:
    train: list[int]
    calib: list[int]
    test: list[int]


def plan(days: int = DAYS, train_every: int = 7) -> Plan:
    start = days - TEST_DAYS
    calib = [start - 1 - H - 7 * k for k in range(8)][::-1]
    train = list(range(119, calib[0] - H, train_every))
    test = list(range(start - 1, days - H, 7))
    return Plan(train, calib, test)


def mase_scale(y: np.ndarray, upto: int) -> np.ndarray:
    """In-sample mean absolute error of the seasonal naive forecast (Hyndman and Koehler 2006)."""
    d = np.abs(y[:, 7:upto] - y[:, : upto - 7]).mean(1)
    return np.maximum(d, 1e-3)


def pinball(y, q_pred, qs) -> np.ndarray:
    qs = np.asarray(qs)
    diff = y[:, None] - q_pred
    return np.maximum(qs * diff, (qs - 1) * diff)


def _baseline_interval(y, d, horizon, alpha):
    """Seasonal naive with an interval from its own past errors (what a spreadsheet would do)."""
    past = y[:, d - 90 : d + 1]
    err = past[:, 7:] - past[:, :-7]
    lo_q, hi_q = np.quantile(err, [alpha / 2, 1 - alpha / 2], axis=1)
    pt = M.seasonal_naive(y, d, horizon)
    return np.maximum(pt + lo_q[:, None], 0), pt + hi_q[:, None]


def run(p: Panel | None = None, train_every: int = 7, max_iter: int = 250, log=print) -> dict:
    p = p or simulate()
    pl = plan(p.y.shape[1], train_every)
    t0 = time.perf_counter()
    Xtr, ttr, _ = F.rows(p, pl.train)
    model = M.GlobalQuantile(max_iter=max_iter).fit(Xtr, ttr)
    fit_s = time.perf_counter() - t0
    if log:
        log(f"trained on {len(Xtr):,} rows in {fit_s:.0f}s")
    qs = np.array(M.QUANTILES)
    i10, i90, i05, i95, i50 = (list(qs).index(q) for q in (0.1, 0.9, 0.05, 0.95, 0.5))

    # calibration: CQR margins per nominal level and horizon week
    Xc, _, ic = F.rows(p, pl.calib)
    # Intervals are judged on jittered sales z = y + U(0, 1): counts tie at whole numbers, which makes any
    # integer interval cover more or less than asked. Jittering is the standard fix for discrete outcomes.
    yz = p.y + np.random.default_rng(7).uniform(0, 1, p.y.shape)
    yc = yz[ic[:, 0], ic[:, 1] + ic[:, 2]]
    sc_c = np.exp(Xc[:, F.NAMES.index("log_scale")])
    pc = model.predict_z(Xc)
    week_c = (ic[:, 2] - 1) // 7
    levels = {"80": (i10, i90, 0.2), "95": (i05, i95, 0.05)}
    margins = {
        lv: np.array(
            [
                C.side_margins(pc[week_c == w, a], pc[week_c == w, b], yc[week_c == w], sc_c[week_c == w], al)
                for w in range(4)
            ]
        )
        for lv, (a, b, al) in levels.items()
    }

    # test: every model, every origin, every horizon
    Xt, _, it = F.rows(p, pl.test)
    yt = p.y[it[:, 0], it[:, 1] + it[:, 2]]
    yt_z = yz[it[:, 0], it[:, 1] + it[:, 2]]
    sc_t = np.exp(Xt[:, F.NAMES.index("log_scale")])
    t1 = time.perf_counter()
    pt = model.predict(Xt)
    pt_z = model.predict_z(Xt)
    pred_ms = 1000 * (time.perf_counter() - t1) / len(Xt) * 1000  # per 1000 rows
    week_t = (it[:, 2] - 1) // 7
    sn = np.concatenate([M.seasonal_naive(p.y, d)[:, h - 1] for d in pl.test for h in range(1, H + 1)])
    sm = np.concatenate([M.seasonal_mean(p.y, d)[:, h - 1] for d in pl.test for h in range(1, H + 1)])
    assert len(sn) == len(yt)
    ms = mase_scale(p.y, pl.test[0] + 1)[it[:, 0]]
    shifted = (p.shift_day[it[:, 0]] >= 0) & (it[:, 1] + it[:, 2] >= p.shift_day[it[:, 0]])

    def mase(f, mask=slice(None)):
        return float((np.abs(yt - f)[mask] / ms[mask]).mean())

    point = {"seasonal_naive": mase(sn), "seasonal_mean_4w": mase(sm), "global_gbm_median": mase(pt[:, i50])}
    point_by_week = {
        name: [mase(f, week_t == w) for w in range(4)]
        for name, f in (("seasonal_naive", sn), ("global_gbm_median", pt[:, i50]))
    }
    wql = float(pinball(yt, pt, qs).sum() / np.abs(yt).sum())
    wql_naive = float(pinball(yt, np.repeat(sn[:, None], len(qs), 1), qs).sum() / np.abs(yt).sum())

    intervals = {}
    for lv, (a, b, al) in levels.items():
        lo_r, hi_r = pt_z[:, a], pt_z[:, b]
        mg = np.array(margins[lv])[week_t]
        lo_c, hi_c = C.apply_sides(lo_r, hi_r, mg, sc_t)
        bl = [_baseline_interval(yz, d, H, al) for d in pl.test]
        lo_b = np.concatenate([b_[0][:, h - 1] for b_ in bl for h in range(1, H + 1)])
        hi_b = np.concatenate([b_[1][:, h - 1] for b_ in bl for h in range(1, H + 1)])

        def cov(lo, hi, mask=slice(None)):
            inside = (yt_z >= lo) & (yt_z <= hi)
            return float(inside[mask].mean())

        def width(lo, hi):
            return float(((hi - lo) / sc_t).mean())

        intervals[lv] = {
            "target": 1 - al,
            "naive_residual": {"coverage": cov(lo_b, hi_b), "width": width(lo_b, hi_b)},
            "quantile_model": {
                "coverage": cov(lo_r, hi_r),
                "width": width(lo_r, hi_r),
                "coverage_shifted": cov(lo_r, hi_r, shifted),
            },
            "cqr": {
                "coverage": cov(lo_c, hi_c),
                "width": width(lo_c, hi_c),
                "coverage_shifted": cov(lo_c, hi_c, shifted),
                "coverage_by_week": [cov(lo_c, hi_c, week_t == w) for w in range(4)],
            },
        }

    # adaptive conformal on next-week forecasts (h = 1..7), walking forward one week at a time
    wk = week_t == 0
    a, b, al = levels["80"]
    cal_s = C.scores(pc[week_c == 0, a], pc[week_c == 0, b], yc[week_c == 0], sc_c[week_c == 0])
    aci = C.ACI(cal_s, p.n, al, gamma=0.03)
    static = C.cqr_margin(cal_s, al)  # the same one-margin rule, never updated
    hit_static, hit_aci = np.zeros(len(yt), bool), np.zeros(len(yt), bool)
    for d in pl.test:
        rows = np.where(wk & (it[:, 1] == d))[0]
        s = it[rows, 0]
        lo_s, hi_s = C.apply(pt_z[rows, a], pt_z[rows, b], static, sc_t[rows])
        lo_a, hi_a = C.apply(pt_z[rows, a], pt_z[rows, b], aci.margin(s), sc_t[rows])
        hit_static[rows] = (yt_z[rows] >= lo_s) & (yt_z[rows] <= hi_s)
        hit_aci[rows] = (yt_z[rows] >= lo_a) & (yt_z[rows] <= hi_a)
        aci.update(s, ~hit_aci[rows])
    adaptive = {
        "target": 1 - al,
        "static_cqr": {"all": float(hit_static[wk].mean()), "shifted": float(hit_static[wk & shifted].mean())},
        "aci": {"all": float(hit_aci[wk].mean()), "shifted": float(hit_aci[wk & shifted].mean())},
    }

    # inventory: order the critical-ratio quantile for next week's days, compare profit with perfect knowledge
    price, cost = p.price[it[wk, 0]], p.unit_cost[it[wk, 0]]
    cr = (price - cost) / price
    demand = yt[wk]

    def profit(q):
        return float((price * np.minimum(q, demand) - cost * q).sum())

    best = profit(demand)
    inventory = {
        "critical_ratio_mean": float(cr.mean()),
        "order_seasonal_naive": profit(sn[wk]) / best,
        "order_median_forecast": profit(pt[wk, i50]) / best,
        "order_critical_quantile": profit(M.quantile_at(M.QUANTILES, pt[wk], cr)) / best,
    }
    return {
        "data": {
            "series": int(p.n),
            "days": int(p.y.shape[1]),
            "zero_share": float((p.y == 0).mean()),
            "series_with_level_shift": int((p.shift_day >= 0).sum()),
            "train_rows": len(Xtr),
            "test_rows": len(Xt),
            "train_origins": len(pl.train),
            "calibration_origins": len(pl.calib),
            "test_origins": len(pl.test),
        },
        "timing": {"fit_seconds": fit_s, "predict_ms_per_1000_rows": pred_ms},
        "point_mase": point,
        "point_mase_by_week": point_by_week,
        "wql": {"global_gbm": wql, "seasonal_naive": wql_naive},
        "intervals": intervals,
        "adaptive": adaptive,
        "inventory": inventory,
    }
