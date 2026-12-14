"""Features for one global model that forecasts every series and every horizon at once.

A row is (series, forecast origin d, horizon h): everything known at the end of day d, plus what is known
in advance about day d + h (weekday, season, holiday, planned promotion). Sales are divided by the
series' recent level, so one model serves fast and slow sellers alike, and the forecast is scaled back.
"""

from __future__ import annotations

import numpy as np

from .simulate import START_WEEKDAY, Panel

HORIZON = 28
NAMES = (
    "h",
    "dow",
    "doy_sin",
    "doy_cos",
    "holiday",
    "promo",
    "promo_days_next_7",
    "promo_last_7",
    "last",
    "mean_7",
    "mean_28",
    "same_dow_mean_4w",
    "same_dow_last",
    "zero_share_28",
    "trend_28_vs_91",
    "std_28",
    "category",
    "log_scale",
)


def scale_at(y: np.ndarray, d: int) -> np.ndarray:
    """Recent level per series at origin d (mean of the last 28 days, floored to avoid dividing by ~0)."""
    return np.maximum(y[:, d - 27 : d + 1].mean(1), 0.5)


def rows(p: Panel, origins: list[int], horizon: int = HORIZON, series: np.ndarray | None = None):
    """Feature matrix, scaled targets (NaN past the end of data), and (series, origin, h) index."""
    series = np.arange(p.n) if series is None else series
    y = p.y[series]
    promo = p.promo[series]
    X, T, idx = [], [], []
    for d in origins:
        sc = scale_at(y, d)
        last = y[:, d] / sc
        m7 = y[:, d - 6 : d + 1].mean(1) / sc
        m28 = y[:, d - 27 : d + 1].mean(1) / sc
        m91 = y[:, d - 90 : d + 1].mean(1) / sc
        zero = (y[:, d - 27 : d + 1] == 0).mean(1)
        sd = y[:, d - 27 : d + 1].std(1) / sc
        promo_last = promo[:, d - 6 : d + 1].sum(1)
        for h in range(1, horizon + 1):
            t = d + h
            same = [t - 7 * k for k in range(1, 5) if t - 7 * k <= d]
            same = same or [t - 7 * ((t - d) // 7 + 1)]
            sdm = y[:, same].mean(1) / sc
            sdl = y[:, max(same)] / sc
            pt = promo[:, t] if t < p.y.shape[1] else np.zeros(len(series))
            pn = promo[:, t : t + 7].sum(1) if t < p.y.shape[1] else np.zeros(len(series))
            hol = p.holiday[t] if t < p.y.shape[1] else 0.0
            doy = 2 * np.pi * (t % 365) / 365.25
            f = np.column_stack(
                [
                    np.full(len(series), h),
                    np.full(len(series), (t + START_WEEKDAY) % 7),
                    np.full(len(series), np.sin(doy)),
                    np.full(len(series), np.cos(doy)),
                    np.full(len(series), hol),
                    pt,
                    pn,
                    promo_last,
                    last,
                    m7,
                    m28,
                    sdm,
                    sdl,
                    zero,
                    m28 / np.maximum(m91, 1e-3),
                    sd,
                    p.category[series],
                    np.log(sc),
                ]
            )
            X.append(f)
            T.append(y[:, t] / sc if t < p.y.shape[1] else np.full(len(series), np.nan))
            idx.append(np.column_stack([series, np.full(len(series), d), np.full(len(series), h)]))
    return np.vstack(X), np.concatenate(T), np.vstack(idx)
