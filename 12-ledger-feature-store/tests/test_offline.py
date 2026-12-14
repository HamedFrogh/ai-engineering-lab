import numpy as np
import pytest

from ledger.offline import OfflineStore
from ledger.registry import AGGREGATES, DAY, FEATURES, validate
from ledger.simulate import DAYS, HOUR, World, nightly


def tiny_world(orders_ts, ticket_ts=(), cancelled=None):
    n = len(orders_ts)
    orders = {
        "customer": np.zeros(n, dtype=np.int64),
        "ts": np.array(orders_ts, dtype=np.int64),
        "amount_cents": np.full(n, 2_000, dtype=np.int64),
        "cancelled": np.array(cancelled or [0] * n, dtype=np.int64),
    }
    orders["avail"] = orders["ts"].copy()
    tickets = {"customer": np.zeros(len(ticket_ts), dtype=np.int64), "ts": np.array(ticket_ts, dtype=np.int64)}
    tickets["avail"] = nightly(tickets["ts"])
    empty = {k: np.zeros(0, dtype=np.int64) for k in ("customer", "ts", "avail")}
    rollup = {**empty, "orders": np.zeros(0, dtype=np.int64), "sessions": np.zeros(0, dtype=np.int64)}
    src = {"orders": orders, "sessions": dict(empty), "tickets": tickets, "daily_rollup": rollup}
    labels = {k: np.zeros(0, dtype=np.int64) for k in ("customer", "t", "y")}
    return World(np.array([-30 * DAY]), np.array([0]), src, labels)


def at(world, day, mode="pit"):
    x = OfflineStore(world).features(np.array([0]), np.array([int(day * DAY)]), mode)[0]
    return dict(zip(FEATURES, x, strict=True))


def test_windows_are_trailing_and_exclusive_of_the_start():
    w = tiny_world([1 * DAY, 5 * DAY, 9 * DAY, 12 * DAY])
    f = at(w, 12)
    assert f["orders_7d"] == 2  # days 9 and 12; day 5 is exactly 7 days back and falls out
    assert f["orders_30d"] == 4
    assert f["avg_order_30d"] == 20.0
    assert f["days_since_order"] == 0


def test_cancelled_orders_count_separately():
    f = at(tiny_world([1 * DAY, 2 * DAY], cancelled=[0, 1]), 3)
    assert f["orders_30d"] == 1 and f["cancel_rate_30d"] == 0.5


def test_ticket_is_invisible_until_the_nightly_load():
    w = tiny_world([1 * DAY], ticket_ts=[10 * DAY + 15 * HOUR])
    assert at(w, 10.9)["tickets_30d"] == 0  # filed at 15:00, loaded at 02:00 tomorrow
    assert at(w, 10.9, "event_time")["tickets_30d"] == 1  # the leak: joined on when it happened
    assert at(w, 11 + 2 / 24)["tickets_30d"] == 1


def test_no_history_means_capped_recency():
    f = at(tiny_world([]), 5)
    assert f["orders_30d"] == 0 and f["days_since_order"] == 90


def test_data_contract_rejects_non_monotone_availability():
    w = tiny_world([1 * DAY, 2 * DAY])
    w.sources["orders"]["avail"] = np.array([3 * DAY, 2 * DAY])
    with pytest.raises(ValueError, match="not monotone"):
        OfflineStore(w)


def test_snapshot_mode_ignores_the_row_time(world):
    off = OfflineStore(world)
    c = np.array([3, 3])
    t = np.array([60 * DAY, 90 * DAY])
    snap = off.features(c, t, "snapshot")
    assert np.array_equal(snap[0], snap[1])


def test_definitions_are_valid_and_complete():
    assert validate() == []
    assert len({a.name for a in AGGREGATES}) == len(AGGREGATES)


def test_labels_look_at_the_next_seven_days_only(world):
    lab = world.labels
    assert lab["t"].max() + 7 * DAY <= DAYS * DAY
    assert 0.2 < lab["y"].mean() < 0.8
