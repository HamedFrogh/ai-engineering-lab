"""Gates and the Markdown report."""

from __future__ import annotations

import json
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
LANGS = {"ru": "Russian", "kk": "Kazakh", "en": "English"}


def gates(r: dict) -> dict[str, bool]:
    c, db, av, rm, ms = r["conversations"], r["double_booking"], r["availability"], r["reminders"], r["messy"]
    m = c["manage"]
    return {
        "simulated customers: >= 95% end with the right booking": c["success"] >= 0.95,
        "every language >= 90%": all(v >= 0.9 for v in c["success_by_language"].values()),
        "a free time the customer asked for is always the one booked": c["asked_time"]["got_asked_time"]
        == c["asked_time"]["asked_time_free"]
        > 0,
        "every cancel by chat goes through": m["cancel_ok"] == m["cancel_tried"] > 0,
        ">= 90% of reschedules by chat go through": m["move_ok"] >= 0.9 * m["move_tried"],
        "64 parallel bookings of one slot: exactly 1 wins": db["winners"] == 1,
        "no overlapping bookings after a month of parallel booking": db["overlaps"] == 0,
        "availability matches a brute-force checker on every slot": av["mismatches"] == 0 and av["slots_checked"] > 0,
        "reminders: none late, missing, doubled, unwanted or after the start": rm["bookings"] > 0
        and rm["late"] == rm["missing"] == rm["duplicates"] == rm["unwanted"] == rm["after_start"] == 0,
        "hand-written messy messages (held out): >= 80% read exactly right": ms["held_out"]["exact"] >= 0.8,
        "p99 reply time under 50 ms (no AI)": c["latency_ms"]["p99"] < 50,
    }


def markdown(r: dict) -> str:
    g = gates(r)
    c, db, av, rm, ms = r["conversations"], r["double_booking"], r["availability"], r["reminders"], r["messy"]
    m = c["manage"]
    lines = [
        "# Zapis benchmark",
        "",
        f"Sample business: {r['business']} (3 staff, 6 services, Asia/Almaty). Clock fixed at {r['now']}. "
        "Rule-based reading only (no AI), so every number below is reproducible offline.",
        "",
        "## Conversations",
        "",
        f"{c['customers']} simulated customers write in Russian, Kazakh or English, asking for a service, a day and "
        "sometimes a time or part of the day, then answer the assistant's questions. Every 20 customers get a fresh "
        f"calendar that is already about 30% booked ({c['prefilled_bookings']:,} walk-in bookings in total), so many "
        "asked-for times are taken and the assistant has to offer others.",
        "",
        "| Language | Customers | Right booking |",
        "|---|---|---|",
    ]
    for k, name in LANGS.items():
        lines.append(f"| {name} | {c['count_by_language'][k]} | {c['success_by_language'][k]:.1%} |")
    a = c["asked_time"]
    lines += [
        f"| **All** | {c['customers']} | **{c['success']:.1%}** |",
        "",
        f"- Mean turns to a confirmed booking: {c['mean_turns']:.1f} (opening message, pick, name and phone, yes).",
        f"- Asked for an exact time that was free: {a['asked_time_free']}, and got exactly it: {a['got_asked_time']}. "
        f"Asked for a taken time: {a['asked_time_taken']}, offered the nearest free times instead.",
        f"- Cancel by chat: {m['cancel_ok']}/{m['cancel_tried']}. Reschedule by chat to the next day: "
        f"{m['move_ok']}/{m['move_tried']} (the rest land on a later day when the next day is full).",
        f"- Reply time: p50 {c['latency_ms']['p50']} ms, p99 {c['latency_ms']['p99']} ms.",
        "",
        "The simulated phrasings and the parser were written by the same person, so 100% here means the common "
        "phrasings are covered, not that every real customer will be understood. The messy set below is the "
        "harder test.",
        "",
        "## Messy, hand-written messages",
        "",
        'Typos, slang, transliteration ("manikyur zavtra v 5"), voice-to-text and mixed Russian and Kazakh. '
        "Scored on whether service, day and time are all read exactly right.",
        "",
        "| Set | Messages | Exactly right |",
        "|---|---|---|",
        f"| Dev (used to improve the parser) | {ms['dev']['cases']} | {ms['dev']['exact']:.0%} |",
        f"| Held out (never used for tuning) | {ms['held_out']['cases']} | **{ms['held_out']['exact']:.0%}** |",
        "",
    ]
    if ms["held_out"]["misses"]:
        lines += ["Held-out misses (the assistant then asks a follow-up question instead of guessing):", ""]
        lines += [f'- "{x["text"]}": expected {x["expected"]}, read {x["got"]}' for x in ms["held_out"]["misses"]]
        lines.append("")
    lines += [
        "## Double booking",
        "",
        f"{db['racers']} threads, each with its own SQLite connection, try to book the same slot at the same moment: "
        f"**{db['winners']} wins**, the rest get `{', '.join(db['loser_codes'])}`. Then 16 threads book at random "
        f"for a month ({db['random_bookings']} bookings made): **{db['overlaps']} overlaps** for any staff member.",
        "",
        "## Availability",
        "",
        f"On 40 random calendars, every 15-minute start for every service and staff member was checked against a "
        f"slow checker written straight from the rules (hours, breaks, 10-minute buffer, lead time, closed days): "
        f"{av['slots_checked']:,} slots, **{av['mismatches']} mismatches**.",
        "",
        "## Reminders",
        "",
        f"{rm['bookings']} bookings made at random moments over three weeks, the timer ticking every 5 minutes. "
        f"Reminders 24 h and 2 h before; a reminder whose moment passed before the booking was made is skipped. "
        f"Sent {rm['reminders_sent']}: late {rm['late']}, missing {rm['missing']}, doubled {rm['duplicates']}, "
        f"unwanted {rm['unwanted']}, after the start {rm['after_start']}.",
        "",
        "## Gates",
        "",
    ]
    lines += [f"- [{'x' if ok else ' '}] {k}" for k, ok in g.items()]
    lines += ["", f"Run time: {r['seconds']} s.", ""]
    return "\n".join(lines)


def write(r: dict) -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "report.json").write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n")
    (ARTIFACTS / "report.md").write_text(markdown(r))


def load() -> dict:
    return json.loads((ARTIFACTS / "report.json").read_text())
