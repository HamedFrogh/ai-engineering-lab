"""Who may be shown to whom. Pure functions, so the audit and the tests can check them directly."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

MODES = ("friends", "study", "dating")
GENDERS = ("woman", "man", "nonbinary")


@dataclass(frozen=True)
class Person:
    id: int
    university_id: str
    birth_date: date
    status: str
    hidden: bool
    verified_until: datetime | None
    no_dating: bool
    dating_confirmed: bool
    friends_on: bool
    study_on: bool
    dating_on: bool
    gender: str | None
    interested_in: frozenset[str]
    has_profile: bool = True


def age_on(birth: date, today: date) -> int:
    return today.year - birth.year - ((today.month, today.day) < (birth.month, birth.day))


def is_adult(person: Person, today: date) -> bool:
    return age_on(person.birth_date, today) >= 18


def is_verified(person: Person, now: datetime) -> bool:
    return person.verified_until is not None and person.verified_until > now


def in_good_standing(person: Person, now: datetime) -> bool:
    """Active, verified, has a profile and is not hidden by reports. Needed to browse, like and chat."""
    return person.status == "active" and not person.hidden and person.has_profile and is_verified(person, now)


def mode_on(person: Person, mode: str) -> bool:
    return {"friends": person.friends_on, "study": person.study_on, "dating": person.dating_on}[mode]


def dating_allowed(person: Person, today: date) -> bool:
    return is_adult(person, today) and person.dating_confirmed and not person.no_dating


def can_pair(a: Person, b: Person, mode: str, now: datetime, minors_friends_with_adults: bool = False) -> bool:
    """Whether `a` may see, like or be matched with `b` in `mode`. Symmetric by construction."""
    if mode not in MODES or a.id == b.id:
        return False
    if not (in_good_standing(a, now) and in_good_standing(b, now)):
        return False
    if not (mode_on(a, mode) and mode_on(b, mode)):
        return False
    today = now.date()
    a_adult, b_adult = is_adult(a, today), is_adult(b, today)
    if mode == "dating":
        if not (dating_allowed(a, today) and dating_allowed(b, today)):
            return False
        if not (a.gender and b.gender):
            return False
        return a.gender in b.interested_in and b.gender in a.interested_in
    # Friends and study: anyone under 18 only meets people at their own university,
    # and in friends mode only other under-18s unless the operator turns that on.
    if not (a_adult and b_adult):
        if a.university_id != b.university_id:
            return False
        if mode == "friends" and a_adult != b_adult and not minors_friends_with_adults:
            return False
    return True


def score(viewer: dict, cand: dict, mode: str) -> tuple[int, list[str]]:
    """A simple, explainable ranking: shared courses, interests and languages."""

    def tags(p: dict, key: str) -> set[str]:
        return {t for t in (p.get(key) or "").split(",") if t}

    reasons: list[str] = []
    points = 0
    courses = tags(viewer, "courses") & tags(cand, "courses")
    interests = tags(viewer, "interests") & tags(cand, "interests")
    langs = tags(viewer, "languages") & tags(cand, "languages")
    if courses:
        points += (4 if mode == "study" else 2) * len(courses)
        reasons.append("same course: " + ", ".join(sorted(courses)[:3]))
    if interests:
        points += 2 * len(interests)
        reasons.append("both like " + ", ".join(sorted(interests)[:3]))
    if langs:
        points += len(langs)
        reasons.append("speaks " + ", ".join(sorted(langs)[:3]))
    if viewer.get("program") and viewer.get("program") == cand.get("program"):
        points += 2
        reasons.append("same program")
    vy, cy = viewer.get("year_of_study"), cand.get("year_of_study")
    if vy and cy and abs(vy - cy) <= 1:
        points += 1
    return points, reasons
