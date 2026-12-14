"""Customers of an online shop and a 10%-off coupon campaign, with the true effect of the coupon
known for every customer, so every estimate can be checked against the truth.

Four kinds of customer hide in the data:
- persuadables: lapsing customers who like discounts; the coupon brings them back,
- sure things: frequent, recent buyers who would buy anyway; a coupon only gives away margin,
- lost causes: long gone; nothing changes,
- sleeping dogs: unhappy, rarely-reading customers; a marketing message pushes them away.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURES = [
    "tenure_months",
    "orders_12m",
    "days_since_last",
    "avg_basket",
    "email_open_rate",
    "discount_share",
    "app_user",
    "support_contacts_90d",
    "region",
]

MARGIN = 0.40  # gross margin on a basket
DISCOUNT = 0.10  # coupon value, paid only when the customer buys
SEND_COST = 0.05  # cost of sending one coupon, dollars


@dataclass
class Customers:
    x: np.ndarray  # (n, len(FEATURES))
    p0: np.ndarray  # true P(buy | no coupon)
    p1: np.ndarray  # true P(buy | coupon)

    @property
    def basket(self) -> np.ndarray:
        return self.x[:, FEATURES.index("avg_basket")]

    @property
    def uplift(self) -> np.ndarray:
        return self.p1 - self.p0

    def profit(self, treat: np.ndarray, p0=None, p1=None) -> np.ndarray:
        """Expected profit per customer under a treatment decision (true probabilities by default)."""
        p0 = self.p0 if p0 is None else p0
        p1 = self.p1 if p1 is None else p1
        b = self.basket
        return np.where(treat, p1 * b * (MARGIN - DISCOUNT) - SEND_COST, p0 * b * MARGIN)

    def incremental_profit(self, p0=None, p1=None) -> np.ndarray:
        return self.profit(np.ones(len(self.p0), bool), p0, p1) - self.profit(np.zeros(len(self.p0), bool), p0, p1)


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def customers(n: int, rng: np.random.Generator) -> Customers:
    tenure = np.minimum(rng.exponential(20, n), 120)
    freq = rng.gamma(1.5, 2.5, n)
    orders = rng.poisson(freq)
    days_since = np.minimum(rng.exponential(365 / (freq + 0.5), n), 720)
    basket = rng.lognormal(np.log(60), 0.5, n)
    opens = rng.beta(2, 5, n)
    discount = rng.beta(1.5, 4, n)
    app = (rng.random(n) < 0.4).astype(float)
    support = rng.poisson(0.3 + 1.2 * (rng.random(n) < 0.12), n)
    region = rng.integers(0, 4, n).astype(float)
    x = np.column_stack([tenure, orders, days_since, basket, opens, discount, app, support, region])

    recency = np.log1p(days_since)
    base = -1.7 + 0.10 * orders - 0.55 * (recency - 3.5) + 0.5 * app + 0.8 * opens - 0.25 * (region == 3)
    lapsing = np.exp(-(((recency - 4.2) / 0.8) ** 2))  # ~30 to 180 days since the last order
    tau = 3.2 * discount * lapsing + 1.0 * opens * lapsing
    tau += 0.25 * (orders < 2) * discount
    annoyed = (support >= 2) & (opens < 0.2)
    tau = np.where(annoyed, -0.9 - 0.3 * support, tau)
    tau -= 0.15 * (days_since > 400)
    p0 = _sigmoid(base)
    p1 = _sigmoid(base + tau)
    return Customers(x, p0, p1)


def experiment(n: int, rng: np.random.Generator, p_treat: float = 0.5) -> dict:
    """A randomised pilot: half get the coupon, outcomes are drawn from the true probabilities."""
    c = customers(n, rng)
    t = (rng.random(n) < p_treat).astype(int)
    y = (rng.random(n) < np.where(t == 1, c.p1, c.p0)).astype(int)
    return {"c": c, "t": t, "y": y, "e": np.full(n, p_treat)}


def observational(n: int, rng: np.random.Generator) -> dict:
    """Last year's campaign: marketing sent coupons mostly to engaged, frequent customers."""
    c = customers(n, rng)
    x = c.x
    score = -1.0 + 3.0 * x[:, FEATURES.index("email_open_rate")] + 0.15 * x[:, FEATURES.index("orders_12m")]
    e = _sigmoid(score)
    t = (rng.random(n) < e).astype(int)
    y = (rng.random(n) < np.where(t == 1, c.p1, c.p0)).astype(int)
    return {"c": c, "t": t, "y": y, "e": e}
