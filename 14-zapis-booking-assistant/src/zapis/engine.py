"""The booking engine: availability, bookings, cancellations, reminders and a waitlist, in SQLite.

Every write runs inside BEGIN IMMEDIATE, so two customers asking for the same slot at the same moment are
serialised: one gets it, the other is offered the next free times. Times are local to the business, stored as
ISO strings ("2026-12-18T15:00").
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from .config import WEEKDAYS, Business

SCHEMA = """
CREATE TABLE IF NOT EXISTS bookings (
  id INTEGER PRIMARY KEY, service TEXT NOT NULL, staff TEXT NOT NULL, start TEXT NOT NULL, end TEXT NOT NULL,
  client TEXT NOT NULL, phone TEXT NOT NULL, lang TEXT NOT NULL DEFAULT 'ru', channel TEXT NOT NULL DEFAULT 'web',
  status TEXT NOT NULL DEFAULT 'confirmed', created TEXT NOT NULL, reminded TEXT NOT NULL DEFAULT '',
  chat TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS bookings_staff_start ON bookings(staff, start);
CREATE TABLE IF NOT EXISTS waitlist (
  id INTEGER PRIMARY KEY, service TEXT NOT NULL, day TEXT NOT NULL, phone TEXT NOT NULL, client TEXT NOT NULL,
  lang TEXT NOT NULL, channel TEXT NOT NULL, created TEXT NOT NULL, offered TEXT NOT NULL DEFAULT '',
  chat TEXT NOT NULL DEFAULT ''
);
"""


class BookingError(Exception):
    """A booking that cannot be made; `code` says why so the dialog can answer in any language."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}")
        self.code = code


@dataclass(frozen=True)
class Slot:
    start: datetime
    staff: str

    @property
    def iso(self) -> str:
        return self.start.isoformat(timespec="minutes")


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="minutes")


class Engine:
    def __init__(self, business: Business, path: str = ":memory:"):
        self.b = business
        self.path = path
        self._local = threading.local()
        self._shared = (
            sqlite3.connect(path, check_same_thread=False, isolation_level=None) if path == ":memory:" else None
        )
        self._mem_lock = threading.Lock()
        self.db.executescript(SCHEMA)

    @property
    def db(self) -> sqlite3.Connection:
        if self._shared is not None:
            return self._shared
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            c.execute("PRAGMA journal_mode=WAL")
            self._local.conn = c
        return c

    def _tx(self):
        engine = self

        class Tx:
            def __enter__(self):
                if engine._shared is not None:
                    engine._mem_lock.acquire()
                engine.db.execute("BEGIN IMMEDIATE")
                return engine.db

            def __exit__(self, et, ev, tb):
                engine.db.execute("ROLLBACK" if et else "COMMIT")
                if engine._shared is not None:
                    engine._mem_lock.release()
                return False

        return Tx()

    # ---------- availability ----------
    def _busy(self, staff: str, day: date, db=None) -> list[tuple[datetime, datetime]]:
        db = db or self.db
        rows = db.execute(
            "SELECT start, end FROM bookings WHERE staff=? AND status='confirmed' AND start LIKE ?",
            (staff, day.isoformat() + "%"),
        ).fetchall()
        buf = timedelta(minutes=self.b.buffer_minutes)
        return [(datetime.fromisoformat(a), datetime.fromisoformat(e) + buf) for a, e in rows]

    def _fits(self, staff_id: str, service_id: str, start: datetime, now: datetime, db=None) -> str | None:
        """None if the slot is bookable, else the reason."""
        st = self.b.staff[staff_id]
        svc = self.b.services[service_id]
        if service_id not in st.services:
            return "staff_cannot"
        day = start.date()
        if day in self.b.closed_dates:
            return "closed"
        if start < now + timedelta(minutes=self.b.min_lead_minutes):
            return "too_soon"
        if day > (now + timedelta(days=self.b.max_days_ahead)).date():
            return "too_far"
        hours = st.hours.get(WEEKDAYS[start.weekday()])
        if not hours:
            return "not_working"
        end = start + timedelta(minutes=svc.minutes)
        open_, close = (datetime.combine(day, h) for h in hours)
        if start < open_ or end > close:
            return "outside_hours"
        if (start - open_).seconds // 60 % self.b.slot_minutes:
            return "off_grid"
        for a, e in st.breaks:
            if start < datetime.combine(day, e) and end > datetime.combine(day, a):
                return "break"
        buf = timedelta(minutes=self.b.buffer_minutes)
        for a, e in self._busy(staff_id, day, db):
            if start < e and end + buf > a:  # e already includes the buffer after that booking
                return "taken"
        return None

    def available(self, service_id: str, day: date, now: datetime, staff: str | None = None) -> list[Slot]:
        if service_id not in self.b.services:
            raise BookingError("unknown_service", service_id)
        out = []
        candidates = [self.b.staff[staff]] if staff else self.b.staff_for(service_id)
        for st in candidates:
            hours = st.hours.get(WEEKDAYS[day.weekday()])
            if not hours:
                continue
            t = datetime.combine(day, hours[0])
            close = datetime.combine(day, hours[1])
            while t < close:
                if self._fits(st.id, service_id, t, now) is None:
                    out.append(Slot(t, st.id))
                t += timedelta(minutes=self.b.slot_minutes)
        return sorted(out, key=lambda s: (s.start, s.staff))

    def nearest(
        self, service_id: str, wanted: datetime, now: datetime, staff: str | None = None, k: int = 3, days: int = 7
    ) -> list[Slot]:
        """The k free slots closest to the wanted time, looking up to `days` days ahead, one per start time."""
        found: list[Slot] = []
        for d in range(days + 1):
            day = wanted.date() + timedelta(days=d)
            found += self.available(service_id, day, now, staff)
            if len({s.start for s in found}) >= 3 * k and d >= 1:
                break
        by_time: dict[datetime, Slot] = {}
        for s in found:
            by_time.setdefault(s.start, s)
        ranked = sorted(by_time.values(), key=lambda s: (abs((s.start - wanted).total_seconds()), s.start))
        return sorted(ranked[:k], key=lambda s: s.start)

    # ---------- writes ----------
    def book(
        self,
        service_id: str,
        start: datetime,
        client: str,
        phone: str,
        now: datetime,
        staff: str | None = None,
        lang: str = "ru",
        channel: str = "web",
        chat: str = "",
    ) -> dict:
        if service_id not in self.b.services:
            raise BookingError("unknown_service", service_id)
        if not phone:
            raise BookingError("no_phone")
        candidates = [staff] if staff else [s.id for s in self.b.staff_for(service_id)]
        end = start + timedelta(minutes=self.b.services[service_id].minutes)
        reasons = []
        with self._tx() as db:
            clash = db.execute(
                "SELECT id FROM bookings WHERE phone=? AND status='confirmed' AND start < ? AND end > ?",
                (phone, _iso(end), _iso(start)),
            ).fetchone()
            if clash:
                raise BookingError("client_overlap", str(clash[0]))
            for sid in candidates:
                why = self._fits(sid, service_id, start, now, db)
                if why is None:
                    cur = db.execute(
                        "INSERT INTO bookings(service, staff, start, end, client, phone, lang, channel, created, chat) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (service_id, sid, _iso(start), _iso(end), client, phone, lang, channel, _iso(now), chat),
                    )
                    return self.get(cur.lastrowid, db)
                reasons.append(why)
        order = ["taken", "break", "outside_hours", "not_working", "off_grid", "too_soon", "too_far", "closed"]
        raise BookingError(min(reasons, key=lambda r: order.index(r) if r in order else 99) if reasons else "no_staff")

    def get(self, booking_id: int, db=None) -> dict:
        db = db or self.db
        row = db.execute("SELECT * FROM bookings WHERE id=?", (booking_id,)).fetchone()
        if row is None:
            raise BookingError("not_found", str(booking_id))
        cols = [c[0] for c in db.execute("SELECT * FROM bookings LIMIT 0").description]
        return dict(zip(cols, row, strict=True))

    def upcoming(self, phone: str, now: datetime) -> list[dict]:
        ids = self.db.execute(
            "SELECT id FROM bookings WHERE phone=? AND status='confirmed' AND start>=? ORDER BY start",
            (phone, _iso(now)),
        ).fetchall()
        return [self.get(i) for (i,) in ids]

    def cancel(self, booking_id: int, phone: str, now: datetime) -> dict:
        with self._tx() as db:
            b = self.get(booking_id, db)
            if b["phone"] != phone:
                raise BookingError("not_yours")
            if b["status"] != "confirmed":
                raise BookingError("not_active")
            if datetime.fromisoformat(b["start"]) - now < timedelta(hours=self.b.cancel_until_hours):
                raise BookingError("too_late_to_cancel")
            db.execute("UPDATE bookings SET status='cancelled' WHERE id=?", (booking_id,))
        return self.get(booking_id)

    def reschedule(self, booking_id: int, phone: str, start: datetime, now: datetime) -> dict:
        """Move a booking atomically: the old slot is released only if the new one is secured."""
        with self._tx() as db:
            b = self.get(booking_id, db)
            if b["phone"] != phone or b["status"] != "confirmed":
                raise BookingError("not_yours" if b["phone"] != phone else "not_active")
            if datetime.fromisoformat(b["start"]) - now < timedelta(hours=self.b.cancel_until_hours):
                raise BookingError("too_late_to_cancel")
            db.execute("UPDATE bookings SET status='moving' WHERE id=?", (booking_id,))
            end = start + timedelta(minutes=self.b.services[b["service"]].minutes)
            reasons = []
            for sid in [b["staff"]] + [s.id for s in self.b.staff_for(b["service"]) if s.id != b["staff"]]:
                why = self._fits(sid, b["service"], start, now, db)
                if why is None:
                    db.execute(
                        "UPDATE bookings SET status='confirmed', staff=?, start=?, end=?, reminded='' WHERE id=?",
                        (sid, _iso(start), _iso(end), booking_id),
                    )
                    return self.get(booking_id, db)
                reasons.append(why)
            db.execute("UPDATE bookings SET status='confirmed' WHERE id=?", (booking_id,))
        raise BookingError(reasons[0] if reasons else "no_staff")

    # ---------- reminders and waitlist ----------
    def reminders_due(self, now: datetime) -> list[dict]:
        """Bookings whose next reminder is due, each marked as sent so a retry never sends it twice.

        A reminder whose moment had already passed when the booking was made is skipped: someone who books
        3 hours ahead gets the 2-hour reminder only, not a "see you tomorrow" message a minute after booking.
        """
        out = []
        with self._tx() as db:
            rows = db.execute(
                "SELECT id, start, reminded, created FROM bookings WHERE status='confirmed' AND start > ?", (_iso(now),)
            ).fetchall()
            for bid, start, reminded, created in rows:
                sent = set(filter(None, reminded.split(",")))
                begin = datetime.fromisoformat(start)
                left = begin - now
                made = datetime.fromisoformat(created)
                due = [
                    h
                    for h in self.b.reminders_hours
                    if left <= timedelta(hours=h) and str(h) not in sent and begin - timedelta(hours=h) > made
                ]
                if not due:
                    continue
                h = min(due)  # the closest one; a booking made 3 h ahead skips the 24 h reminder
                sent |= {str(x) for x in self.b.reminders_hours if x >= h}
                db.execute("UPDATE bookings SET reminded=? WHERE id=?", (",".join(sorted(sent, key=int)), bid))
                out.append({**self.get(bid, db), "hours": h})
        return out

    def join_waitlist(
        self,
        service_id: str,
        day: date,
        client: str,
        phone: str,
        now: datetime,
        lang: str = "ru",
        channel: str = "web",
        chat: str = "",
    ) -> int:
        with self._tx() as db:
            cur = db.execute(
                "INSERT INTO waitlist(service, day, phone, client, lang, channel, created, chat) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (service_id, day.isoformat(), phone, client, lang, channel, _iso(now), chat),
            )
            return cur.lastrowid

    def waitlist_offers(self, now: datetime) -> list[dict]:
        """For each waiting customer whose day now has a free slot, the first slot to offer (once)."""
        out = []
        rows = self.db.execute(
            "SELECT id, service, day, phone, client, lang, channel, chat FROM waitlist WHERE offered='' AND day >= ?",
            (now.date().isoformat(),),
        ).fetchall()
        for wid, service, day, phone, client, lang, channel, chat in rows:
            slots = self.available(service, date.fromisoformat(day), now)
            if slots:
                self.db.execute("UPDATE waitlist SET offered=? WHERE id=?", (slots[0].iso, wid))
                out.append(
                    {
                        "waitlist_id": wid,
                        "service": service,
                        "slot": slots[0].iso,
                        "staff": slots[0].staff,
                        "phone": phone,
                        "client": client,
                        "lang": lang,
                        "channel": channel,
                        "chat": chat,
                    }
                )
        return out

    # ---------- admin ----------
    def day_schedule(self, day: date) -> list[dict]:
        ids = self.db.execute(
            "SELECT id FROM bookings WHERE start LIKE ? AND status='confirmed' ORDER BY staff, start",
            (day.isoformat() + "%",),
        ).fetchall()
        return [self.get(i) for (i,) in ids]

    def mark(self, booking_id: int, status: str) -> dict:
        if status not in ("done", "no_show"):
            raise BookingError("bad_status", status)
        with self._tx() as db:
            db.execute("UPDATE bookings SET status=? WHERE id=?", (status, booking_id))
        return self.get(booking_id)

    def export_csv(self) -> str:
        import csv
        import io

        buf = io.StringIO()
        cur = self.db.execute("SELECT * FROM bookings ORDER BY start")
        w = csv.writer(buf)
        w.writerow([c[0] for c in cur.description])
        w.writerows(cur.fetchall())
        return buf.getvalue()
