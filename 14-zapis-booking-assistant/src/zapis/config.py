"""Business configuration: services, staff, opening hours and rules. One JSON file per business."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, time
from pathlib import Path

DEFAULT = Path(__file__).with_name("business.json")
WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
LANGS = ("ru", "kk", "en")


def _t(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


@dataclass
class Service:
    id: str
    minutes: int
    price: int
    names: dict[str, str]
    aliases: list[str]


@dataclass
class Staff:
    id: str
    name: str
    names: list[str]
    services: list[str]
    hours: dict[str, tuple[time, time]]
    breaks: list[tuple[time, time]]


@dataclass
class Business:
    name: str
    timezone: str
    address: dict[str, str]
    payment: dict[str, str]
    currency: str
    slot_minutes: int
    buffer_minutes: int
    min_lead_minutes: int
    max_days_ahead: int
    cancel_until_hours: int
    reminders_hours: list[int]
    closed_dates: set[date]
    services: dict[str, Service]
    staff: dict[str, Staff]
    faq: list[dict] = field(default_factory=list)

    def staff_for(self, service_id: str) -> list[Staff]:
        return [s for s in self.staff.values() if service_id in s.services]


def validate(raw: dict) -> list[str]:
    """Problems that would make the assistant give wrong answers; empty when the file is usable."""
    problems = []
    sids = {s["id"] for s in raw.get("services", [])}
    for key in ("name", "timezone", "services", "staff", "slot_minutes"):
        if key not in raw:
            problems.append(f"missing {key}")
    for s in raw.get("services", []):
        if s.get("minutes", 0) <= 0 or s.get("minutes", 0) % raw.get("slot_minutes", 15):
            problems.append(f"service {s.get('id')}: minutes must be a positive multiple of slot_minutes")
        for lang in LANGS:
            if lang not in s.get("names", {}):
                problems.append(f"service {s.get('id')}: no {lang} name")
        if not any(s["id"] in st.get("services", []) for st in raw.get("staff", [])):
            problems.append(f"service {s.get('id')}: nobody can do it")
    for st in raw.get("staff", []):
        for sid in st.get("services", []):
            if sid not in sids:
                problems.append(f"staff {st.get('id')}: unknown service {sid}")
        for day, (a, b) in st.get("hours", {}).items():
            if day not in WEEKDAYS or _t(a) >= _t(b):
                problems.append(f"staff {st.get('id')}: bad hours for {day}")
    return problems


def load(path: str | Path | None = None) -> Business:
    raw = json.loads(Path(path or DEFAULT).read_text(encoding="utf-8"))
    problems = validate(raw)
    if problems:
        raise ValueError("; ".join(problems))
    services = {s["id"]: Service(s["id"], s["minutes"], s["price"], s["names"], s["aliases"]) for s in raw["services"]}
    staff = {
        st["id"]: Staff(
            st["id"],
            st["name"],
            st["names"],
            st["services"],
            {d: (_t(a), _t(b)) for d, (a, b) in st["hours"].items()},
            [(_t(a), _t(b)) for a, b in st.get("breaks", [])],
        )
        for st in raw["staff"]
    }
    return Business(
        raw["name"],
        raw["timezone"],
        raw["address"],
        raw["payment"],
        raw.get("currency", ""),
        raw["slot_minutes"],
        raw.get("buffer_minutes", 0),
        raw.get("min_lead_minutes", 0),
        raw.get("max_days_ahead", 30),
        raw.get("cancel_until_hours", 0),
        raw.get("reminders_hours", []),
        {date.fromisoformat(d) for d in raw.get("closed_dates", [])},
        services,
        staff,
        raw.get("faq", []),
    )
