"""Six months of a food-delivery app: customers, orders, app sessions and support tickets.

Each source reaches the feature store on its own schedule, which is what makes point-in-time
correctness hard:
- orders stream in immediately,
- app sessions arrive in hourly micro-batches (visible up to an hour after they happen),
- support tickets are loaded by a nightly warehouse job at 02:00 the next day,
- a nightly rollup table has one row per customer per day (orders and sessions that day), stamped
  with the start of the day it summarises and loaded at 02:00 the next day. Joining it on its
  timestamp is the classic leak: the row for "today" also counts what happens after the
  prediction time.

Customers order at their own rate, drift away after bad experiences (cancelled or late orders,
which often lead to a ticket), and sometimes come back. The label is the one a retention team
would use: will this customer place an order in the next 7 days?
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DAY = 86_400
HOUR = 3_600
DAYS = 180


@dataclass
class World:
    signup_ts: np.ndarray  # per customer
    plan_plus: np.ndarray  # per customer, 0/1
    sources: dict[str, dict[str, np.ndarray]]  # name -> {"customer", "ts", "avail", ...}
    labels: dict[str, np.ndarray]  # {"customer", "t", "y"}

    @property
    def customers(self) -> int:
        return len(self.signup_ts)


def nightly(ts: np.ndarray) -> np.ndarray:
    """Visible at 02:00 the day after it happened."""
    return (ts // DAY + 1) * DAY + 2 * HOUR


def simulate(n_customers: int = 4_000, seed: int = 12) -> World:
    rng = np.random.default_rng(seed)
    n = n_customers
    signup = (rng.uniform(-200, 150, n) * DAY).astype(np.int64)
    plus = (rng.random(n) < 0.25).astype(np.int64)
    base = rng.lognormal(np.log(0.9), 0.7, n) * np.where(plus == 1, 1.5, 1.0) / 7  # orders per day
    engaged = np.ones(n, dtype=bool)
    last_bad = np.full(n, -(10**9), dtype=np.int64)

    orders: dict[str, list] = {"customer": [], "ts": [], "amount_cents": [], "cancelled": []}
    sessions: dict[str, list] = {"customer": [], "ts": []}
    tickets: dict[str, list] = {"customer": [], "ts": []}

    for d in range(DAYS):
        day0 = d * DAY
        active = signup <= day0
        recent_bad = (day0 - last_bad) <= 3 * DAY
        churn = active & engaged & (rng.random(n) < 0.004 + 0.06 * recent_bad)
        back = active & ~engaged & (rng.random(n) < 0.012)
        engaged = (engaged & ~churn) | back

        weekend = 1.3 if d % 7 in (5, 6) else 1.0
        rate = np.where(active, base * np.where(engaged, 1.0, 0.05) * weekend, 0.0)
        k = rng.poisson(rate)
        cust = np.repeat(np.arange(n), k)
        m = len(cust)
        if m:
            dinner = rng.random(m) < 0.6
            hour = np.where(dinner, rng.uniform(18, 22, m), rng.uniform(11, 14, m))
            ts = day0 + (hour * HOUR).astype(np.int64)
            cancelled = rng.random(m) < 0.06
            late = ~cancelled & (rng.random(m) < 0.08)
            bad = cancelled | late
            orders["customer"].append(cust)
            orders["ts"].append(ts)
            orders["amount_cents"].append((rng.lognormal(np.log(2_800), 0.45, m)).astype(np.int64))
            orders["cancelled"].append(cancelled.astype(np.int64))
            last_bad[cust[bad]] = np.maximum(last_bad[cust[bad]], ts[bad])
            t_mask = bad & (rng.random(m) < 0.55)
            tickets["customer"].append(cust[t_mask])
            tickets["ts"].append(ts[t_mask] + rng.integers(10 * 60, 6 * HOUR, t_mask.sum()))
            # people open the app just before they order
            pre = rng.integers(1, 3, m)
            sc = np.repeat(cust, pre)
            sessions["customer"].append(sc)
            sessions["ts"].append(np.repeat(ts, pre) - rng.integers(2 * 60, 50 * 60, len(sc)))
        # browsing without ordering, more for engaged customers
        bk = rng.poisson(np.where(active, np.where(engaged, 0.5 + 2.5 * base, 0.08), 0.0))
        bc = np.repeat(np.arange(n), bk)
        sessions["customer"].append(bc)
        sessions["ts"].append(day0 + rng.integers(7 * HOUR, 24 * HOUR, len(bc)))

    def pack(cols: dict[str, list]) -> dict[str, np.ndarray]:
        out = {k: np.concatenate(v).astype(np.int64) for k, v in cols.items()}
        order = np.lexsort((out["ts"], out["customer"]))
        return {k: v[order] for k, v in out.items()}

    src = {"orders": pack(orders), "sessions": pack(sessions), "tickets": pack(tickets)}
    src["orders"]["avail"] = src["orders"]["ts"].copy()
    src["sessions"]["avail"] = (src["sessions"]["ts"] // HOUR + 1) * HOUR
    src["tickets"]["avail"] = nightly(src["tickets"]["ts"])
    src["daily_rollup"] = rollup(src["orders"], src["sessions"])
    for s in src.values():
        keep = s["ts"] < DAYS * DAY
        for key in list(s):
            s[key] = s[key][keep]

    return World(signup, plus, src, make_labels(signup, src["orders"], rng))


def rollup(orders: dict, sessions: dict) -> dict[str, np.ndarray]:
    """One row per customer and day with any activity: {customer, ts=day start, orders, sessions}."""
    good = orders["cancelled"] == 0
    ok = orders["customer"][good] * DAYS * 2 + orders["ts"][good] // DAY
    sk = sessions["customer"] * DAYS * 2 + sessions["ts"] // DAY
    keys = np.union1d(ok, sk)
    n_orders = np.zeros(len(keys), dtype=np.int64)
    n_sessions = np.zeros(len(keys), dtype=np.int64)
    np.add.at(n_orders, np.searchsorted(keys, ok), 1)
    np.add.at(n_sessions, np.searchsorted(keys, sk), 1)
    day = keys % (DAYS * 2)
    ts = day * DAY
    return {
        "customer": keys // (DAYS * 2),
        "ts": ts,
        "orders": n_orders,
        "sessions": n_sessions,
        "avail": nightly(ts),
    }


def make_labels(signup: np.ndarray, orders: dict, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """One prediction time a week per customer, at a random hour; label = an order in the next 7 days."""
    n = len(signup)
    offset = rng.integers(0, 7, n)
    cs, ts = [], []
    for week_day in range(35, DAYS - 7, 7):
        t = (week_day + offset) * DAY + rng.integers(0, DAY, n)
        ok = (signup < t) & (t + 7 * DAY <= DAYS * DAY)
        cs.append(np.arange(n)[ok])
        ts.append(t[ok])
    c, t = np.concatenate(cs), np.concatenate(ts)
    good = orders["cancelled"] == 0
    oc, ot = orders["customer"][good], orders["ts"][good]
    key = oc * 2**32 + ot
    lo = np.searchsorted(key, c * 2**32 + t, side="right")
    hi = np.searchsorted(key, c * 2**32 + t + 7 * DAY, side="right")
    return {"customer": c, "t": t, "y": (hi > lo).astype(np.int64)}
