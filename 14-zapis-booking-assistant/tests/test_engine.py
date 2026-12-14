import tempfile
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
from conftest import NOW

from zapis.engine import BookingError, Engine

TUE = datetime(2026, 12, 15)


def test_book_and_refuse_same_slot(engine):
    b = engine.book("manicure", TUE.replace(hour=11), "Aliya", "+77011234567", NOW, "dana")
    assert b["status"] == "confirmed" and b["end"] == "2026-12-15T12:00"
    with pytest.raises(BookingError) as e:
        engine.book("manicure", TUE.replace(hour=11, minute=30), "Sam", "+77017654321", NOW, "dana")
    assert e.value.code == "taken"


def test_buffer_after_a_booking(engine):
    engine.book("manicure", TUE.replace(hour=10), "A", "+77011111111", NOW, "dana")  # ends 11:00, buffer to 11:10
    with pytest.raises(BookingError):
        engine.book("brows", TUE.replace(hour=11), "B", "+77012222222", NOW, "dana")
    engine.book("brows", TUE.replace(hour=11, minute=15), "B", "+77012222222", NOW, "dana")


def test_rules(engine, biz):
    with pytest.raises(BookingError) as e:
        engine.book("manicure", datetime(2026, 12, 16, 11), "A", "+77011111111", NOW)  # closed day
    assert e.value.code == "closed"
    with pytest.raises(BookingError) as e:
        engine.book("manicure", NOW + timedelta(minutes=30), "A", "+77011111111", NOW)
    assert e.value.code in ("too_soon", "taken", "outside_hours", "not_working")
    with pytest.raises(BookingError) as e:
        engine.book("manicure", TUE.replace(hour=13, minute=15), "A", "+77011111111", NOW, "dana")  # break 13:00-13:30
    assert e.value.code == "break"
    assert engine.available("manicure", date(2026, 12, 16), NOW) == []


def test_client_cannot_be_in_two_places(engine):
    engine.book("manicure", TUE.replace(hour=11), "A", "+77011111111", NOW, "dana")
    with pytest.raises(BookingError) as e:
        engine.book("haircut", TUE.replace(hour=11), "A", "+77011111111", NOW, "aigerim")
    assert e.value.code == "client_overlap"


def test_nearest_is_ordered_and_unique(engine):
    want = TUE.replace(hour=11)
    engine.book("manicure", want, "A", "+77011111111", NOW, "dana")
    near = engine.nearest("manicure", want, NOW)
    assert len(near) == 3 and len({s.start for s in near}) == 3
    assert [s.start for s in near] == sorted(s.start for s in near)  # shown in time order
    every = {s.start for d in range(3) for s in engine.available("manicure", want.date() + timedelta(days=d), NOW)}
    gap = lambda t: abs((t - want).total_seconds())  # noqa: E731
    assert max(gap(s.start) for s in near) <= sorted(gap(t) for t in every)[2]  # and they are the 3 closest


def test_cancel_window_and_reschedule(engine):
    b = engine.book("manicure", TUE.replace(hour=11), "A", "+77011111111", NOW, "dana")
    with pytest.raises(BookingError) as e:
        engine.cancel(b["id"], "+77019999999", NOW)
    assert e.value.code == "not_yours"
    moved = engine.reschedule(b["id"], "+77011111111", TUE.replace(hour=15), NOW)
    assert moved["start"] == "2026-12-15T15:00" and moved["id"] == b["id"]
    with pytest.raises(BookingError) as e:
        engine.cancel(b["id"], "+77011111111", TUE.replace(hour=13))  # 2 h before, rule is 3 h
    assert e.value.code == "too_late_to_cancel"
    assert engine.cancel(b["id"], "+77011111111", NOW)["status"] == "cancelled"


def test_reschedule_into_taken_slot_keeps_old(engine):
    a = engine.book("manicure", TUE.replace(hour=11), "A", "+77011111111", NOW, "dana")
    engine.book("manicure", TUE.replace(hour=15), "B", "+77012222222", NOW, "dana")
    with pytest.raises(BookingError):
        engine.reschedule(a["id"], "+77011111111", TUE.replace(hour=15), NOW)
    assert engine.get(a["id"])["start"] == "2026-12-15T11:00" and engine.get(a["id"])["status"] == "confirmed"


def test_reminders_once_and_skip_past_ones(engine):
    b = engine.book("manicure", TUE.replace(hour=11), "A", "+77011111111", NOW, "dana")
    assert engine.reminders_due(NOW) == []
    due = engine.reminders_due(TUE.replace(hour=11) - timedelta(hours=24))
    assert [r["hours"] for r in due] == [24]
    assert engine.reminders_due(TUE.replace(hour=11) - timedelta(hours=23)) == []
    assert [r["hours"] for r in engine.reminders_due(TUE.replace(hour=9))] == [2]
    assert engine.reminders_due(TUE.replace(hour=10)) == []
    late = engine.book("brows", TUE.replace(hour=16), "C", "+77013333333", TUE.replace(hour=12), "dana")
    assert [r["hours"] for r in engine.reminders_due(TUE.replace(hour=14))] == [2]  # no "see you tomorrow"
    assert b["id"] != late["id"]


def test_waitlist_offer_when_slot_frees(engine):
    day = date(2026, 12, 15)
    made = []
    while slots := engine.available("brows", day, NOW):
        made.append(engine.book("brows", slots[0].start, "X", f"+7701{len(made):07d}", NOW, slots[0].staff))
    wid = engine.join_waitlist("brows", day, "W", "+77015555555", NOW)
    assert engine.waitlist_offers(NOW) == []
    engine.cancel(made[3]["id"], made[3]["phone"], NOW)
    offers = engine.waitlist_offers(NOW)
    assert [o["waitlist_id"] for o in offers] == [wid] and offers[0]["slot"] == made[3]["start"]
    assert engine.waitlist_offers(NOW) == []  # offered once


def test_parallel_bookings_one_winner():
    from zapis.config import load

    b = load()
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "t.db")
        Engine(b, path)
        wins, barrier = [], threading.Barrier(16)

        def go(i):
            e = Engine(b, path)
            barrier.wait()
            try:
                e.book("manicure", TUE.replace(hour=11), "R", f"+7701{i:07d}", NOW, "dana")
                wins.append(i)
            except BookingError:
                pass

        ts = [threading.Thread(target=go, args=(i,)) for i in range(16)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert len(wins) == 1


def test_export_csv(engine):
    engine.book("manicure", TUE.replace(hour=11), "Aliya", "+77011234567", NOW, "dana")
    csv = engine.export_csv()
    assert csv.splitlines()[0].startswith("id,") and "Aliya" in csv
