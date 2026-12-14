"""The conversation: one state per customer, kept in SQLite so a restart does not lose a half-made booking.

The dialog never trusts the language layer with a booking. It only collects a service, a day and a time; the
engine decides what is free, and nothing is written until the customer has confirmed the exact slot.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, time, timedelta

from . import llm
from .config import Business
from .engine import BookingError, Engine, Slot
from .nlu import Parsed, parse
from .texts import fmt_day, fmt_when, say

FIELDS = ("service", "staff", "day", "at", "window")
NAME_RE = re.compile(r"[A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі][A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі\-']{1,30}")
NOT_NAMES = {
    "да",
    "нет",
    "иә",
    "жоқ",
    "yes",
    "no",
    "ok",
    "меня",
    "зовут",
    "мой",
    "номер",
    "телефон",
    "my",
    "name",
    "is",
    "phone",
    "number",
    "менің",
    "атым",
    "нөмірім",
}


def _reset(st: dict, lang: str) -> None:
    keep = {k: st[k] for k in ("phone", "name", "channel", "key") if k in st}
    st.clear()
    st.update(keep)
    st["lang"] = lang


def text_of(p: Parsed) -> str:
    return p.raw


def guess_name(text: str) -> str | None:
    """In the contact step, the words that are not a phone number or a filler word are the name."""
    words = [w for w in NAME_RE.findall(text) if w.lower() not in NOT_NAMES]
    return " ".join(w.capitalize() for w in words[:2]) if words else None


class Dialog:
    def __init__(self, engine: Engine, extractor=None):
        self.e = engine
        self.b: Business = engine.b
        self.extract = extractor if extractor is not None else llm.from_env()
        self.e.db.execute(
            "CREATE TABLE IF NOT EXISTS sessions (key TEXT PRIMARY KEY, state TEXT NOT NULL, updated TEXT NOT NULL)"
        )
        self.e.db.execute(
            "CREATE TABLE IF NOT EXISTS handoffs (id INTEGER PRIMARY KEY, key TEXT, text TEXT, created TEXT)"
        )

    # ---------- state ----------
    def _load(self, key: str) -> dict:
        row = self.e.db.execute("SELECT state FROM sessions WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else {}

    def _save(self, key: str, st: dict, now: datetime) -> None:
        self.e.db.execute(
            "INSERT INTO sessions(key, state, updated) VALUES (?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET state=excluded.state, updated=excluded.updated",
            (key, json.dumps(st, ensure_ascii=False), now.isoformat(timespec="minutes")),
        )

    # ---------- helpers ----------
    def _menu(self, lang: str) -> str:
        return "\n".join(
            f"- {s.names[lang]}: {s.price:,} {self.b.currency}".replace(",", " ") for s in self.b.services.values()
        )

    def _slot_list(self, slots: list[Slot], lang: str) -> str:
        return "\n".join(
            f"{i}) {fmt_when(s.start, lang)} ({self.b.staff[s.staff].name})" for i, s in enumerate(slots, 1)
        )

    @staticmethod
    def _slots(st: dict) -> list[Slot]:
        return [Slot(datetime.fromisoformat(a), b) for a, b in st.get("offers", [])]

    def _merge(self, st: dict, p: Parsed) -> None:
        if p.service:
            st["service"] = p.service
        if p.staff:
            st["staff"] = p.staff
        if p.day:
            st["day"] = p.day.isoformat()
            st.pop("at", None)
            st.pop("window", None)
        if p.at:
            st["at"] = p.at.strftime("%H:%M")
            st.pop("window", None)
        elif p.window:
            st["window"] = [t.strftime("%H:%M") for t in p.window]
        if p.phone:
            st["phone"] = p.phone
        if p.name:
            st["name"] = p.name

    def _empty(self, p: Parsed) -> bool:
        return not any(
            [
                p.intent,
                p.service,
                p.staff,
                p.day,
                p.at,
                p.window,
                p.phone,
                p.yes is not None,
                p.choice is not None,
                p.name,
            ]
        )

    # ---------- main entry ----------
    def handle(self, key: str, text: str, now: datetime, phone: str | None = None, channel: str = "web") -> str:
        st = self._load(key)
        p = parse(text, self.b, now, None)
        if self._empty(p) and self.extract is not None:
            p = llm.merge(p, self.extract(text, self.b, now), self.b)
        lang = st.get("lang") if (p.lang == "en" and st.get("lang") and not any(c.isalpha() for c in text)) else p.lang
        st["lang"] = lang
        if phone and "phone" not in st:
            st["phone"] = phone
        st["channel"] = channel
        st["key"] = key
        try:
            reply = self._route(key, st, p, now, lang, text)
        except BookingError as err:
            reply = self._explain(err, st, lang, now)
        self._save(key, st, now)
        return reply

    def _route(self, key: str, st: dict, p: Parsed, now: datetime, lang: str, text: str) -> str:
        stage = st.get("stage")
        if p.intent == "human":
            self.e.db.execute(
                "INSERT INTO handoffs(key, text, created) VALUES (?,?,?)",
                (key, text, now.isoformat(timespec="minutes")),
            )
            return say("human", lang)
        if p.intent and p.intent.startswith("faq:"):
            topic = p.intent[4:]
            return getattr(self.b, topic)[lang]
        if p.intent == "prices" and not stage:
            if p.service:
                s = self.b.services[p.service]
                return f"{s.names[lang]}: {s.price:,} {self.b.currency}, {s.minutes} min".replace(",", " ")
            return say("prices", lang, menu=self._menu(lang))
        if p.intent in ("cancel", "reschedule", "my_bookings"):
            keep = {k: st[k] for k in ("phone", "name", "channel", "key") if k in st}
            st.clear()
            st.update({**keep, "lang": lang, "flow": p.intent, **({"phone": p.phone} if p.phone else {})})
            return self._manage(st, p, now, lang)
        if st.get("flow") in ("cancel", "reschedule", "my_bookings"):
            return self._manage(st, p, now, lang)
        if p.intent == "greeting" and not stage and not (p.service or p.day or p.at):
            return say("greet", lang, biz=self.b.name)
        if p.intent == "book" and stage == "done":
            for k in (*FIELDS, "offers", "pending", "stage"):
                st.pop(k, None)
        return self._book(st, p, now, lang)

    # ---------- booking flow ----------
    def _book(self, st: dict, p: Parsed, now: datetime, lang: str) -> str:
        st["flow"] = "book"
        stage = st.get("stage")
        if stage == "confirm":
            if p.yes is True:
                return self._commit(st, now, lang)
            if p.yes is False and not (p.day or p.at or p.window or p.service):
                st.pop("pending", None)
                st["stage"] = "collect"
                return say("what_change", lang)
        if stage == "offers":
            if p.choice == 0 and st.get("day"):
                return self._waitlist(st, now, lang)
            slots = self._slots(st)
            if p.choice and 1 <= p.choice <= len(slots):
                st["pending"] = [slots[p.choice - 1].iso, slots[p.choice - 1].staff]
                return self._next(st, now, lang)
        if stage == "contact":
            if not p.name:
                p.name = guess_name(text_of(p))
            if p.phone or p.name:
                self._merge(st, p)
                if st.get("after_contact") == "waitlist" and st.get("phone") and st.get("name"):
                    st.pop("after_contact")
                    return self._waitlist(st, now, lang)
                return self._next(st, now, lang)
        if stage == "waitlist_offer" and p.yes is True:
            st["stage"] = "confirm"
            return self._commit(st, now, lang)
        self._merge(st, p)
        if p.day or p.at or p.window or p.service or p.staff:
            st.pop("pending", None)
        if "service" not in st:
            st["stage"] = "collect"
            return say("ask_service", lang, menu=self._menu(lang))
        if "day" not in st:
            if "at" in st:
                st["day"] = (
                    now.date().isoformat() if self._today_ok(st, now) else (now + timedelta(days=1)).date().isoformat()
                )
            else:
                st["stage"] = "collect"
                return say("ask_day", lang)
        if "pending" not in st:
            return self._offer(st, now, lang)
        return self._next(st, now, lang)

    def _today_ok(self, st: dict, now: datetime) -> bool:
        h, m = map(int, st["at"].split(":"))
        return datetime.combine(now.date(), time(h, m)) > now + timedelta(minutes=self.b.min_lead_minutes)

    def _offer(self, st: dict, now: datetime, lang: str) -> str:
        day = datetime.fromisoformat(st["day"]).date()
        svc = st["service"]
        staff = st.get("staff")
        if staff and svc not in self.b.staff[staff].services:
            staff = None
            st.pop("staff")
        if day in self.b.closed_dates:
            raise BookingError("closed")
        if "at" in st:
            h, m = map(int, st["at"].split(":"))
            wanted = datetime.combine(day, time(h, m))
            for sid in [staff] if staff else [s.id for s in self.b.staff_for(svc)]:
                if self.e._fits(sid, svc, wanted, now) is None:
                    st["pending"] = [wanted.isoformat(timespec="minutes"), sid]
                    return self._next(st, now, lang)
            near = self.e.nearest(svc, wanted, now, staff, days=21)
            st["offers"] = [[s.iso, s.staff] for s in near]
            st["stage"] = "offers"
            if not near:
                return say("not_understood", lang)
            if wanted < now + timedelta(minutes=self.b.min_lead_minutes):
                return say("too_soon", lang, min=self.b.min_lead_minutes) + "\n" + self._slot_list(near, lang)
            return say("taken", lang, time=fmt_when(wanted, lang), list=self._slot_list(near, lang))
        free = self.e.available(svc, day, now, staff)
        note = ""
        if "window" in st:
            a, b = (time.fromisoformat(x) for x in st["window"])
            in_window = [s for s in free if a <= s.start.time() < b]
            if free and not in_window:  # nothing in the evening: say so, then offer the rest of that day
                note = say("no_window", lang) + "\n"
            free = in_window or free
        picks = self._spread(free)
        if not picks:
            if day > (now + timedelta(days=self.b.max_days_ahead)).date():
                raise BookingError("too_far")
            near = self.e.nearest(svc, datetime.combine(day + timedelta(days=1), time(10)), now, staff, days=21)
            st["offers"] = [[s.iso, s.staff] for s in near]
            st["stage"] = "offers"
            return say("none_that_day", lang, day=fmt_day(day, lang), list=self._slot_list(near, lang))
        st["offers"] = [[s.iso, s.staff] for s in picks]
        st["stage"] = "offers"
        return note + say(
            "offers",
            lang,
            service=self.b.services[svc].names[lang],
            day=fmt_day(day, lang),
            list=self._slot_list(picks, lang),
        )

    @staticmethod
    def _spread(free: list[Slot], k: int = 3) -> list[Slot]:
        """Offer choices across the day rather than three neighbouring quarter-hours."""
        by_time: dict[datetime, Slot] = {}
        for s in free:
            by_time.setdefault(s.start, s)
        uniq = sorted(by_time.values(), key=lambda s: s.start)
        if len(uniq) <= k:
            return uniq
        return [uniq[round(i * (len(uniq) - 1) / (k - 1))] for i in range(k)]

    def _next(self, st: dict, now: datetime, lang: str) -> str:
        if not st.get("phone") or not st.get("name"):
            st["stage"] = "contact"
            return say("ask_contact", lang)
        start, staff = st["pending"]
        svc = self.b.services[st["service"]]
        st["stage"] = "confirm"
        return say(
            "confirm",
            lang,
            service=svc.names[lang],
            when=fmt_when(datetime.fromisoformat(start), lang),
            staff=self.b.staff[staff].name,
            price=f"{svc.price:,} {self.b.currency}".replace(",", " "),
        )

    def _commit(self, st: dict, now: datetime, lang: str) -> str:
        start, staff = st["pending"]
        try:
            bk = self.e.book(
                st["service"],
                datetime.fromisoformat(start),
                st["name"],
                st["phone"],
                now,
                staff=staff,
                lang=lang,
                channel=st.get("channel", "web"),
                chat=st.get("key", ""),
            )
        except BookingError as err:
            if err.code != "taken":
                raise
            st.pop("pending")
            near = self.e.nearest(st["service"], datetime.fromisoformat(start), now)
            st["offers"] = [[s.iso, s.staff] for s in near]
            st["stage"] = "offers"
            return say(
                "taken", lang, time=fmt_when(datetime.fromisoformat(start), lang), list=self._slot_list(near, lang)
            )
        st["stage"] = "done"
        for k in (*FIELDS, "offers", "pending"):
            st.pop(k, None)
        return say(
            "booked",
            lang,
            service=self.b.services[bk["service"]].names[lang],
            when=fmt_when(datetime.fromisoformat(bk["start"]), lang),
            staff=self.b.staff[bk["staff"]].name,
            id=bk["id"],
        )

    def _waitlist(self, st: dict, now: datetime, lang: str) -> str:
        if not st.get("phone") or not st.get("name"):
            st["after_contact"] = "waitlist"
            st["stage"] = "contact"
            return say("ask_contact", lang)
        day = datetime.fromisoformat(st["day"]).date()
        self.e.join_waitlist(
            st["service"], day, st["name"], st["phone"], now, lang, st.get("channel", "web"), st.get("key", "")
        )
        st["stage"] = "done"
        return say("waitlisted", lang, day=fmt_day(day, lang))

    # ---------- cancel / reschedule / my bookings ----------
    def _manage(self, st: dict, p: Parsed, now: datetime, lang: str) -> str:
        if p.phone:
            st["phone"] = p.phone
        if not st.get("phone"):
            return say("ask_phone", lang)
        stage = st.get("stage")
        if stage == "pick" and p.choice:
            ids = st.get("ids", [])
            if 1 <= p.choice <= len(ids):
                st["booking"] = ids[p.choice - 1]
                return self._manage_step(st, now, lang)
        if stage == "confirm_cancel":
            if p.yes is True:
                self.e.cancel(st["booking"], st["phone"], now)
                _reset(st, lang)
                return say("cancelled", lang)
            if p.yes is False:
                _reset(st, lang)
                return say("what_change", lang)
        if stage == "new_time":
            return self._move(st, p, now, lang)
        mine = self.e.upcoming(st["phone"], now)
        if not mine:
            _reset(st, lang)
            return say("no_bookings", lang)
        if st["flow"] == "my_bookings":
            lines = [self._describe(b, lang) for b in mine]
            _reset(st, lang)
            return "\n".join(lines)
        if len(mine) == 1:
            st["booking"] = mine[0]["id"]
            return self._manage_step(st, now, lang)
        st["ids"] = [b["id"] for b in mine]
        st["stage"] = "pick"
        lst = "\n".join(f"{i}) {self._describe(b, lang)}" for i, b in enumerate(mine, 1))
        return say("which_booking", lang, list=lst)

    def _describe(self, b: dict, lang: str) -> str:
        return (
            f"{self.b.services[b['service']].names[lang]}, {fmt_when(datetime.fromisoformat(b['start']), lang)}, "
            f"{self.b.staff[b['staff']].name}"
        )

    def _manage_step(self, st: dict, now: datetime, lang: str) -> str:
        b = self.e.get(st["booking"])
        svc = self.b.services[b["service"]].names[lang]
        when = fmt_when(datetime.fromisoformat(b["start"]), lang)
        if st["flow"] == "cancel":
            st["stage"] = "confirm_cancel"
            return say("confirm_cancel", lang, service=svc, when=when)
        st["stage"] = "new_time"
        return say("ask_new_time", lang, service=svc)

    def _move(self, st: dict, p: Parsed, now: datetime, lang: str) -> str:
        b = self.e.get(st["booking"])
        old = datetime.fromisoformat(b["start"])
        if st.get("offers") and p.choice:
            slots = self._slots(st)
            if 1 <= p.choice <= len(slots):
                target = slots[p.choice - 1].start
            else:
                return say("not_understood", lang)
        else:
            day = p.day or old.date()
            if not p.at:
                free = self._spread(self.e.available(b["service"], day, now))
                if not free:
                    near = self.e.nearest(
                        b["service"], datetime.combine(day + timedelta(days=1), time(10)), now, days=21
                    )
                    st["offers"] = [[s.iso, s.staff] for s in near]
                    return say("none_that_day", lang, day=fmt_day(day, lang), list=self._slot_list(near, lang))
                st["offers"] = [[s.iso, s.staff] for s in free]
                return say(
                    "offers",
                    lang,
                    service=self.b.services[b["service"]].names[lang],
                    day=fmt_day(day, lang),
                    list=self._slot_list(free, lang),
                )
            target = datetime.combine(day, p.at)
        try:
            nb = self.e.reschedule(b["id"], st["phone"], target, now)
        except BookingError as err:
            if err.code not in ("taken", "break", "outside_hours", "not_working", "off_grid"):
                raise
            near = self.e.nearest(b["service"], target, now, days=21)
            st["offers"] = [[s.iso, s.staff] for s in near]
            return say("taken", lang, time=fmt_when(target, lang), list=self._slot_list(near, lang))
        _reset(st, lang)
        return say(
            "moved",
            lang,
            service=self.b.services[nb["service"]].names[lang],
            when=fmt_when(datetime.fromisoformat(nb["start"]), lang),
            staff=self.b.staff[nb["staff"]].name,
        )

    def _explain(self, err: BookingError, st: dict, lang: str, now: datetime) -> str:
        if err.code == "closed":
            st.pop("day", None)
            st.pop("at", None)
            return say("closed", lang) + " " + say("ask_day", lang)
        if err.code == "too_far":
            st.pop("day", None)
            return say("too_far", lang, days=self.b.max_days_ahead)
        if err.code == "too_late_to_cancel":
            self.e.db.execute(
                "INSERT INTO handoffs(key, text, created) VALUES (?,?,?)",
                (st.get("phone", ""), "late cancel", now.isoformat(timespec="minutes")),
            )
            _reset(st, lang)
            return say("too_late_to_cancel", lang, h=self.b.cancel_until_hours)
        if err.code == "client_overlap":
            st["stage"] = "collect"
            st.pop("pending", None)
            return say("client_overlap", lang)
        return say("not_understood", lang)

    # ---------- outbound ----------
    def reminder_text(self, b: dict) -> str:
        lang = b["lang"]
        return say(
            "reminder",
            lang,
            service=self.b.services[b["service"]].names[lang],
            when=fmt_when(datetime.fromisoformat(b["start"]), lang),
            staff=self.b.staff[b["staff"]].name,
            biz=self.b.name,
        )

    def offer_waitlist(self, key: str, offer: dict, now: datetime) -> str:
        """Put a freed slot in front of a waitlisted customer; a 'yes' books it through the usual checks."""
        lang = offer["lang"]
        st = {
            "lang": lang,
            "flow": "book",
            "stage": "waitlist_offer",
            "service": offer["service"],
            "pending": [offer["slot"], offer["staff"]],
            "phone": offer["phone"],
            "name": offer["client"],
            "channel": offer["channel"],
            "key": key,
        }
        self._save(key, st, now)
        return say(
            "waitlist_offer",
            lang,
            service=self.b.services[offer["service"]].names[lang],
            when=fmt_when(datetime.fromisoformat(offer["slot"]), lang),
        )
