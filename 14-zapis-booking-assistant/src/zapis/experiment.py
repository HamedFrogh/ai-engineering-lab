"""The Zapis benchmark.

1. Conversations: 600 simulated customers (Russian, Kazakh, English) against a salon that is already half
   booked. Success = a booking for the right service on the right day, at the asked time when it was free,
   or at one of the offered times when it was not.
2. Cancel and reschedule conversations on the bookings just made.
3. Double booking: 64 threads with separate SQLite connections race for one slot, then 16 threads book at
   random for a simulated month; afterwards no two bookings of one staff member may overlap.
4. Availability: every slot the engine offers (and refuses) is checked against a brute-force minute-by-minute
   checker on random calendars.
5. Reminders: a month of bookings, the clock stepped every 5 minutes; every reminder must go out once, on time.
"""

from __future__ import annotations

import itertools
import random
import statistics
import tempfile
import threading
import time as clock
from datetime import datetime, time, timedelta
from pathlib import Path

from .config import WEEKDAYS, load
from .dialog import Dialog
from .engine import BookingError, Engine
from .nlu import _phone
from .simulate import CONTACT, YES, scenario

NOW = datetime(2026, 12, 14, 9, 0)  # a Monday morning
SEED = 14
BLOCK = 20


def _prefill(engine: Engine, rng: random.Random, share: float) -> int:
    """Fill each staff member's next 12 days to about `share` of their working minutes, like a real salon."""
    n = 0
    b = engine.b
    for d in range(0, 12):
        day = NOW.date() + timedelta(days=d)
        for st in b.staff.values():
            hours = st.hours.get(WEEKDAYS[day.weekday()])
            if not hours or day in b.closed_dates:
                continue
            total = (hours[1].hour * 60 + hours[1].minute) - (hours[0].hour * 60 + hours[0].minute)
            busy = 0
            for _ in range(40):
                if busy >= share * total:
                    break
                svc = rng.choice(st.services)
                slots = engine.available(svc, day, NOW, st.id)
                if not slots:
                    continue
                # real calendars fill in blocks, so take the first free slot after a random moment
                pivot = rng.choice(slots).start
                s = min((x for x in slots if x.start >= pivot), key=lambda x: x.start)
                engine.book(svc, s.start, "Walk-in", f"+7700{rng.randrange(10**7):07d}", NOW, st.id)
                busy += b.services[svc].minutes
                n += 1
    return n


def conversations(n: int = 600, seed: int = SEED) -> dict:
    b = load()
    rng = random.Random(seed)
    prefilled = 0
    by_lang: dict[str, list[int]] = {"ru": [], "kk": [], "en": []}
    turns, latencies, failures, made = [], [], [], []
    stats = {"asked_time_free": 0, "asked_time_taken": 0, "got_asked_time": 0}
    for i in range(n):
        if i % BLOCK == 0:  # a fresh, 30%-booked calendar for every block of customers, so the salon never fills up
            engine = Engine(b)
            prefilled += _prefill(engine, rng, 0.3)
            dlg = Dialog(engine, extractor=None)
        sc = scenario(b, NOW, rng)
        key = f"sim:{i}"
        free_at_ask = None
        day_free = bool(engine.available(sc["service"], sc["day"], NOW))
        if sc["time"]:
            want = datetime.combine(sc["day"], sc["time"])
            free_at_ask = any(engine._fits(s.id, sc["service"], want, NOW) is None for s in b.staff_for(sc["service"]))
            stats["asked_time_free" if free_at_ask else "asked_time_taken"] += 1
        msg, ok, used = sc["opener"], False, 0
        for turn in range(1, 9):
            used = turn
            t0 = clock.perf_counter()
            reply = dlg.handle(key, msg, NOW)
            latencies.append(clock.perf_counter() - t0)
            st = dlg._load(key)
            stage = st.get("stage")
            if stage == "done":
                ok = True
                break
            if stage == "contact":
                msg = CONTACT[sc["lang"]][sc["contact_style"]].format(n=sc["name"], p=sc["phone"])
            elif stage == "confirm":
                msg = rng.choice(YES[sc["lang"]])
            elif stage == "offers":
                offers = st["offers"]
                pick = 1
                if sc["part"]:
                    lo, hi = {"morning": (9, 12), "afternoon": (12, 17), "evening": (17, 21)}[sc["part"]]
                    pick = next((j for j, (a, _) in enumerate(offers, 1) if lo <= int(a[11:13]) < hi), 1)
                msg = str(pick)
            else:
                failures.append({"lang": sc["lang"], "said": msg, "reply": reply[:160]})
                break
        else:
            failures.append(
                {"lang": sc["lang"], "said": sc["opener"], "reply": "no booking after 8 turns: " + reply[:120]}
            )
        booking = None
        if ok:
            phone = _phone(sc["phone"])
            mine = engine.upcoming(phone, NOW)
            booking = mine[-1] if mine else None
        right = bool(
            booking
            and booking["service"] == sc["service"]
            and (not day_free or booking["start"][:10] == sc["day"].isoformat())
            and (not (sc["time"] and free_at_ask) or booking["start"][11:16] == sc["time"].strftime("%H:%M"))
        )
        if right and sc["time"] and free_at_ask:
            stats["got_asked_time"] += 1
        if ok and not right:
            failures.append({"lang": sc["lang"], "said": sc["opener"], "reply": f"booked {booking}"[:160]})
        by_lang[sc["lang"]].append(int(right))
        if right:
            turns.append(used)
            made.append((key, sc, booking, engine, dlg))

    # cancel and reschedule a sample of what was booked
    manage = {"cancel_ok": 0, "cancel_tried": 0, "move_ok": 0, "move_tried": 0}
    later = NOW + timedelta(minutes=5)
    for j, (key, sc, bk, engine, dlg) in enumerate(made[:200]):
        lang = sc["lang"]
        if j % 2 == 0:
            manage["cancel_tried"] += 1
            dlg.handle(
                key,
                {"ru": "Хочу отменить запись", "kk": "Жазылудан бас тартамын", "en": "I need to cancel"}[lang],
                later,
            )
            dlg.handle(key, YES[lang][0], later)
            manage["cancel_ok"] += int(engine.get(bk["id"])["status"] == "cancelled")
        else:
            manage["move_tried"] += 1
            dlg.handle(
                key,
                {
                    "ru": "Можно перенести запись?",
                    "kk": "Жазылуды ауыстыруға бола ма?",
                    "en": "Can I reschedule my appointment?",
                }[lang],
                later,
            )
            target = datetime.fromisoformat(bk["start"]) + timedelta(days=1)
            r = dlg.handle(
                key,
                {"ru": f"на {target.day:02d}.{target.month:02d}", "kk": f"{target:%d.%m}", "en": f"{target:%d.%m}"}[
                    lang
                ],
                later,
            )
            st = dlg._load(key)
            if st.get("offers"):
                dlg.handle(key, "1", later)
            nb = engine.get(bk["id"])
            manage["move_ok"] += int(nb["status"] == "confirmed" and nb["start"] != bk["start"])
            _ = r
    overall = [x for v in by_lang.values() for x in v]
    lat = sorted(latencies)
    return {
        "customers": n,
        "prefilled_bookings": prefilled,
        "success": sum(overall) / len(overall),
        "success_by_language": {k: (sum(v) / len(v) if v else None) for k, v in by_lang.items()},
        "count_by_language": {k: len(v) for k, v in by_lang.items()},
        "mean_turns": statistics.mean(turns) if turns else None,
        "asked_time": stats,
        "manage": manage,
        "latency_ms": {"p50": round(1000 * lat[len(lat) // 2], 2), "p99": round(1000 * lat[int(len(lat) * 0.99)], 2)},
        "failures": failures[:12],
        "failure_count": len(failures),
    }


def double_booking(seed: int = SEED) -> dict:
    b = load()
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "race.db")
        Engine(b, path)
        slot = datetime(2026, 12, 15, 11, 0)
        wins, errors = [], []
        barrier = threading.Barrier(64)

        def racer(i: int):
            e = Engine(b, path)
            barrier.wait()
            try:
                e.book("manicure", slot, f"R{i}", f"+7701{i:07d}", NOW, staff="dana")
                wins.append(i)
            except BookingError as err:
                errors.append(err.code)

        ts = [threading.Thread(target=racer, args=(i,)) for i in range(64)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()

        rng = random.Random(seed)
        made = [0]

        def worker(w: int):
            e = Engine(b, path)
            r = random.Random(rng.random() + w)
            for k in range(60):
                svc = r.choice(list(b.services))
                day = NOW.date() + timedelta(days=r.randint(1, 28))
                st = r.choice(b.staff_for(svc))
                hours = st.hours.get(WEEKDAYS[day.weekday()])
                if not hours:
                    continue
                mins = r.randrange(hours[0].hour * 60, hours[1].hour * 60, 15)
                try:
                    e.book(
                        svc, datetime.combine(day, time(mins // 60, mins % 60)), "W", f"+7702{w:03d}{k:04d}", NOW, st.id
                    )
                    made[0] += 1
                except BookingError:
                    pass

        ts = [threading.Thread(target=worker, args=(w,)) for w in range(16)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        e = Engine(b, path)
        rows = e.db.execute(
            "SELECT staff, start, end FROM bookings WHERE status='confirmed' ORDER BY staff, start"
        ).fetchall()
        overlaps = 0
        buf = timedelta(minutes=b.buffer_minutes)
        for (s1, _a1, e1), (s2, a2, _e2) in itertools.pairwise(rows):
            if s1 == s2 and datetime.fromisoformat(a2) < datetime.fromisoformat(e1) + buf:
                overlaps += 1
    return {
        "racers": 64,
        "winners": len(wins),
        "loser_codes": sorted(set(errors)),
        "random_bookings": made[0],
        "rows": len(rows),
        "overlaps": overlaps,
    }


def availability_oracle(trials: int = 40, seed: int = SEED) -> dict:
    """Compare the engine with a slow, obviously-correct checker written straight from the rules."""
    b = load()
    rng = random.Random(seed)
    buf = timedelta(minutes=b.buffer_minutes)
    checked = mismatches = 0
    examples = []
    for _ in range(trials):
        e = Engine(b)
        _prefill(e, rng, rng.uniform(0.1, 0.6))
        now = NOW + timedelta(minutes=15 * rng.randrange(0, 4 * 24))
        day = now.date() + timedelta(days=rng.randint(0, 6))
        for svc in b.services:
            got = {(s.start, s.staff) for s in e.available(svc, day, now)}
            for st in b.staff.values():
                busy = [
                    (datetime.fromisoformat(a), datetime.fromisoformat(z))
                    for a, z in e.db.execute(
                        "SELECT start, end FROM bookings WHERE staff=? AND status='confirmed'", (st.id,)
                    ).fetchall()
                ]
                for minute in range(0, 24 * 60, b.slot_minutes):
                    start = datetime.combine(day, time(minute // 60, minute % 60))
                    end = start + timedelta(minutes=b.services[svc].minutes)
                    hours = st.hours.get(WEEKDAYS[day.weekday()])
                    ok = (
                        svc in st.services
                        and hours is not None
                        and day not in b.closed_dates
                        and start >= now + timedelta(minutes=b.min_lead_minutes)
                        and datetime.combine(day, hours[0]) <= start
                        and end <= datetime.combine(day, hours[1])
                        and ((start - datetime.combine(day, hours[0])).seconds // 60) % b.slot_minutes == 0
                        and all(
                            end <= datetime.combine(day, a) or start >= datetime.combine(day, z) for a, z in st.breaks
                        )
                        and all(end + buf <= a or start >= z + buf for a, z in busy)
                    )
                    if ok != ((start, st.id) in got):
                        mismatches += 1
                        if len(examples) < 5:
                            examples.append(f"{svc} {st.id} {start:%Y-%m-%d %H:%M} oracle={ok}")
                    checked += 1
    return {"slots_checked": checked, "mismatches": mismatches, "examples": examples}


def reminders(seed: int = SEED) -> dict:
    """A month of bookings made at random moments; the clock moves in 5-minute ticks like the service's timer."""
    b = load()
    rng = random.Random(seed)
    e = Engine(b)
    step = timedelta(minutes=5)
    booking_times = sorted(NOW + step * rng.randrange(0, 12 * 24 * 21) for _ in range(250))
    made: dict[int, datetime] = {}
    sent: dict[int, list[tuple[int, datetime]]] = {}
    t, k = NOW, 0
    end = NOW + timedelta(days=30)
    while t <= end:
        while k < len(booking_times) and booking_times[k] <= t:
            svc = rng.choice(list(b.services))
            day = t.date() + timedelta(days=rng.choice([0, 0, 1, 1, 2, 5]))
            slots = e.available(svc, day, t)
            if slots:
                s = rng.choice(slots)
                bk = e.book(svc, s.start, "R", f"+7703{k:07d}", t, s.staff)
                made[bk["id"]] = t
            k += 1
        for r in e.reminders_due(t):
            sent.setdefault(r["id"], []).append((r["hours"], t))
        t += step
    late = dup = missing = after_start = extra = 0
    for bid, made_at in made.items():
        start = datetime.fromisoformat(e.get(bid)["start"])
        got = sent.get(bid, [])
        hours = [h for h, _ in got]
        dup += len(hours) - len(set(hours))
        extra += len(set(hours) - {h for h in b.reminders_hours if start - timedelta(hours=h) > made_at})
        # every reminder whose moment comes after the booking was made
        expect = {h for h in b.reminders_hours if start - timedelta(hours=h) > made_at}
        missing += len(expect - set(hours))
        for h, at in got:
            due = max(start - timedelta(hours=h), made_at)
            late += int(at - due > step)
            after_start += int(at >= start)
    return {
        "bookings": len(made),
        "reminders_sent": sum(len(v) for v in sent.values()),
        "late": late,
        "duplicates": dup,
        "missing": missing,
        "unwanted": extra,
        "after_start": after_start,
    }


def messy_phrasing() -> dict:
    """Hand-written messages with typos and slang. The dev list was used to improve the parser; the held-out
    list was written before that work and never looked at while tuning, so its score is the honest one."""
    from .messy import CASES, HELD_OUT
    from .nlu import parse

    b = load()
    out = {}
    for name, cases in (("dev", CASES), ("held_out", HELD_OUT)):
        right, misses = 0, []
        for text, svc, day, at in cases:
            p = parse(text, b, NOW)
            got = (p.service, p.day.isoformat() if p.day else None, p.at.strftime("%H:%M") if p.at else None)
            if got == (svc, day, at):
                right += 1
            else:
                misses.append({"text": text, "expected": [svc, day, at], "got": list(got)})
        out[name] = {"cases": len(cases), "exact": right / len(cases), "misses": misses}
    return out


def run(seed: int = SEED) -> dict:
    t0 = clock.perf_counter()
    out = {
        "business": load().name,
        "now": NOW.isoformat(timespec="minutes"),
        "conversations": conversations(seed=seed),
        "double_booking": double_booking(seed),
        "availability": availability_oracle(seed=seed),
        "reminders": reminders(seed),
        "messy": messy_phrasing(),
    }
    out["seconds"] = round(clock.perf_counter() - t0, 1)
    return out
