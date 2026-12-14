"""Feature definitions, declared once and used by both the offline and the online engine.

A source says how late its data becomes visible. An aggregate reads one source (optionally
filtered) over a trailing event-time window. Features are derived from aggregates by one shared
function, so training and serving cannot compute them differently.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DAY = 86_400
CAP_DAYS = 90.0


@dataclass(frozen=True)
class Source:
    name: str
    freshness: str  # how and when its rows become visible
    owner: str


@dataclass(frozen=True)
class Aggregate:
    name: str
    source: str
    op: str  # "count" | "sum" | "last"
    window_days: int | None = None  # None = all history
    field: str | None = None  # for sum
    where: tuple[str, int] | None = None  # (field, value) filter


SOURCES = {
    "orders": Source("orders", "streamed: visible when it happens", "orders-team"),
    "sessions": Source("sessions", "hourly micro-batch: visible at the top of the next hour", "app-analytics"),
    "tickets": Source("tickets", "nightly warehouse load: visible at 02:00 the next day", "support-ops"),
    "daily_rollup": Source(
        "daily_rollup", "nightly table, one row per customer-day stamped at 00:00, visible at 02:00 the next day", "bi"
    ),
}

AGGREGATES = [
    Aggregate("orders_7d", "orders", "count", 7, where=("cancelled", 0)),
    Aggregate("orders_30d", "orders", "count", 30, where=("cancelled", 0)),
    Aggregate("spend_30d", "orders", "sum", 30, field="amount_cents", where=("cancelled", 0)),
    Aggregate("cancels_30d", "orders", "count", 30, where=("cancelled", 1)),
    Aggregate("last_order", "orders", "last", where=("cancelled", 0)),
    Aggregate("last_cancel", "orders", "last", where=("cancelled", 1)),
    Aggregate("sessions_1d", "sessions", "count", 1),
    Aggregate("sessions_7d", "sessions", "count", 7),
    Aggregate("sessions_28d", "sessions", "count", 28),
    Aggregate("last_session", "sessions", "last"),
    Aggregate("tickets_30d", "tickets", "count", 30),
    Aggregate("last_ticket", "tickets", "last"),
    Aggregate("rollup_orders_3d", "daily_rollup", "sum", 3, field="orders"),
    Aggregate("rollup_sessions_3d", "daily_rollup", "sum", 3, field="sessions"),
]

FEATURES = {
    "orders_7d": "non-cancelled orders in the last 7 days",
    "orders_30d": "non-cancelled orders in the last 30 days",
    "avg_order_30d": "average order value in the last 30 days, dollars",
    "cancel_rate_30d": "share of the last 30 days' orders that were cancelled",
    "days_since_order": "days since the last non-cancelled order (capped at 90)",
    "days_since_cancel": "days since the last cancelled order (capped at 90)",
    "sessions_1d": "app sessions in the last 24 hours",
    "sessions_7d": "app sessions in the last 7 days",
    "session_trend": "last week's sessions against the 4-week weekly average",
    "hours_since_session": "hours since the last app session (capped at 90 days)",
    "tickets_30d": "support tickets in the last 30 days",
    "days_since_ticket": "days since the last support ticket (capped at 90)",
    "rollup_orders_3d": "orders in the last 3 days, from the nightly rollup",
    "rollup_sessions_3d": "sessions in the last 3 days, from the nightly rollup",
    "tenure_days": "days since sign-up",
    "plan_plus": "1 if on the paid plan",
}


def validate() -> list[str]:
    """Catch broken definitions before they reach a pipeline."""
    problems = []
    names = [a.name for a in AGGREGATES]
    if len(names) != len(set(names)):
        problems.append("duplicate aggregate names")
    for a in AGGREGATES:
        if a.source not in SOURCES:
            problems.append(f"{a.name}: unknown source {a.source}")
        if a.op not in ("count", "sum", "last"):
            problems.append(f"{a.name}: unknown op {a.op}")
        if a.op == "sum" and not a.field:
            problems.append(f"{a.name}: sum needs a field")
        if a.op != "last" and not a.window_days:
            problems.append(f"{a.name}: {a.op} needs a window")
    return problems


def _since(t: np.ndarray, last: np.ndarray, unit: float) -> np.ndarray:
    gap = np.where(last >= 0, (t - last) / unit, CAP_DAYS * DAY / unit)
    return np.minimum(gap, CAP_DAYS * DAY / unit)


def derive(raw: dict[str, np.ndarray], t: np.ndarray, signup: np.ndarray, plus: np.ndarray) -> np.ndarray:
    """Aggregates -> feature matrix. The only place features are computed, offline and online."""
    orders30, cancels30 = raw["orders_30d"], raw["cancels_30d"]
    cols = {
        "orders_7d": raw["orders_7d"],
        "orders_30d": orders30,
        "avg_order_30d": np.where(orders30 > 0, raw["spend_30d"] / np.maximum(orders30, 1) / 100, 0.0),
        "cancel_rate_30d": cancels30 / np.maximum(orders30 + cancels30, 1),
        "days_since_order": _since(t, raw["last_order"], DAY),
        "days_since_cancel": _since(t, raw["last_cancel"], DAY),
        "sessions_1d": raw["sessions_1d"],
        "sessions_7d": raw["sessions_7d"],
        "session_trend": raw["sessions_7d"] / (raw["sessions_28d"] / 4 + 1),
        "hours_since_session": _since(t, raw["last_session"], 3_600),
        "tickets_30d": raw["tickets_30d"],
        "days_since_ticket": _since(t, raw["last_ticket"], DAY),
        "rollup_orders_3d": raw["rollup_orders_3d"],
        "rollup_sessions_3d": raw["rollup_sessions_3d"],
        "tenure_days": (t - signup) / DAY,
        "plan_plus": plus,
    }
    return np.column_stack([np.asarray(cols[name], dtype=np.float64) for name in FEATURES])
