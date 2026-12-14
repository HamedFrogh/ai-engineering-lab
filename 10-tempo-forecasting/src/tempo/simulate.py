"""Daily unit sales for a retail chain: stores x products, two and a half years.

Each series mixes what real demand has: a level and slow trend, weekly and yearly seasonality, holidays,
promotions that lift sales (and dent the days after), intermittent slow movers, occasional stock-outs that
censor sales at zero, and level shifts (a competitor opens, a product goes viral) that break the past.
Counts are negative binomial, so noise grows with the level. Seeded, so every number can be rebuilt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DAYS = 910  # 2.5 years
START_WEEKDAY = 0  # day 0 is a Monday


@dataclass
class Panel:
    y: np.ndarray  # (series, days) unit sales
    promo: np.ndarray  # (series, days) 1 on promotion days, known in advance
    holiday: np.ndarray  # (days,) 1 on holidays, known in advance
    store: np.ndarray  # (series,) store id
    product: np.ndarray  # (series,) product id
    category: np.ndarray  # (series,) category id
    shift_day: np.ndarray  # (series,) day of a level shift, -1 if none
    price: np.ndarray  # (series,) unit price
    unit_cost: np.ndarray  # (series,) unit cost

    @property
    def n(self) -> int:
        return self.y.shape[0]


def holidays(days: int = DAYS) -> np.ndarray:
    h = np.zeros(days)
    for year in range(days // 365 + 1):
        for d in (0, 45, 120, 185, 250, 330, 358, 359):  # fixed-date holidays
            if year * 365 + d < days:
                h[year * 365 + d] = 1
    return h


def simulate(n_stores: int = 10, n_products: int = 30, seed: int = 0, days: int = DAYS) -> Panel:
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    hol = holidays(days)
    n = n_stores * n_products
    store = np.repeat(np.arange(n_stores), n_products)
    product = np.tile(np.arange(n_products), n_stores)
    category = product % 5
    store_size = rng.lognormal(0, 0.4, n_stores)
    prod_pop = rng.lognormal(0.8, 1.0, n_products)
    weekly_shape = rng.normal(0, 0.25, (5, 7))  # per category
    weekly_shape[:, 5:] += 0.35  # weekends are busier
    yearly_amp = rng.uniform(0.05, 0.45, 5)
    yearly_phase = rng.uniform(0, 2 * np.pi, 5)
    y = np.zeros((n, days))
    promo = np.zeros((n, days))
    shift_day = -np.ones(n, np.int64)
    for i in range(n):
        c = category[i]
        level = store_size[store[i]] * prod_pop[product[i]] * rng.lognormal(0, 0.3)
        trend = rng.normal(0, 0.0004)
        log_mu = np.log(level) + trend * t
        log_mu += weekly_shape[c][(t + START_WEEKDAY) % 7]
        log_mu += yearly_amp[c] * np.sin(2 * np.pi * t / 365.25 + yearly_phase[c])
        log_mu += hol * rng.uniform(0.3, 0.9)
        # promotions: 2-5 day runs, about 8 a year, lift 30-120%, small dip after
        p = np.zeros(days)
        for s0 in rng.choice(days - 6, int(days / 365 * 8), replace=False):
            p[s0 : s0 + int(rng.integers(2, 6))] = 1
        lift = rng.uniform(0.3, 0.8)
        log_mu += lift * p - 0.15 * np.roll(p, 3) * (1 - p)
        if rng.random() < 0.25:  # level shift in the last year
            sd = int(rng.integers(days - 365, days - 30))
            log_mu[sd:] += rng.choice([-1, 1]) * rng.uniform(0.3, 0.7)
            shift_day[i] = sd
        mu = np.exp(log_mu)
        disp = rng.uniform(3, 15)  # negative binomial dispersion: smaller is noisier
        lam = rng.gamma(disp, mu / disp)
        sales = rng.poisson(lam).astype(float)
        # stock-outs: a few multi-day gaps where sales read zero though demand existed
        for s0 in rng.choice(days - 5, int(rng.poisson(2)), replace=False):
            sales[s0 : s0 + int(rng.integers(1, 5))] = 0
        y[i], promo[i] = sales, p
    price = np.round(rng.uniform(2, 40, n_products)[product], 2)
    unit_cost = np.round(price * rng.uniform(0.2, 0.8, n), 2)  # margins from thin to fat
    return Panel(y, promo, hol, store, product, category, shift_day, price, unit_cost)
