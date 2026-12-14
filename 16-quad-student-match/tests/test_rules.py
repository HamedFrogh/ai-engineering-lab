import random
from dataclasses import replace
from datetime import date, datetime

from quad import rules

NOW = datetime(2026, 12, 14, 10, 0)
BASE = rules.Person(
    id=1,
    university_id="nu",
    birth_date=date(2004, 1, 1),
    status="active",
    hidden=False,
    verified_until=datetime(2027, 8, 31),
    no_dating=False,
    dating_confirmed=True,
    friends_on=True,
    study_on=True,
    dating_on=True,
    gender="woman",
    interested_in=frozenset({"man"}),
)
MAN = replace(BASE, id=2, gender="man", interested_in=frozenset({"woman"}))
MINOR = date(2009, 6, 1)  # 17 on NOW


def test_age_counts_birthdays():
    assert rules.age_on(date(2008, 12, 14), date(2026, 12, 14)) == 18
    assert rules.age_on(date(2008, 12, 15), date(2026, 12, 14)) == 17


def test_verified_adults_with_mutual_preferences_pair_in_every_mode():
    for mode in rules.MODES:
        assert rules.can_pair(BASE, MAN, mode, NOW)


def test_dating_needs_mutual_preferences():
    assert not rules.can_pair(BASE, replace(MAN, interested_in=frozenset({"man"})), "dating", NOW)
    assert not rules.can_pair(replace(BASE, interested_in=frozenset({"nonbinary"})), MAN, "dating", NOW)
    assert rules.can_pair(BASE, MAN, "friends", NOW)  # preferences only matter in dating


def test_under_18_never_in_dating_even_with_flags_set():
    teen = replace(MAN, birth_date=MINOR)
    assert not rules.can_pair(BASE, teen, "dating", NOW)
    assert not rules.can_pair(teen, BASE, "dating", NOW)


def test_dating_needs_confirmed_rules_and_no_admin_block():
    assert not rules.can_pair(BASE, replace(MAN, dating_confirmed=False), "dating", NOW)
    assert not rules.can_pair(BASE, replace(MAN, no_dating=True), "dating", NOW)


def test_under_18_stays_in_their_university_and_friends_with_other_under_18s():
    teen = replace(MAN, birth_date=MINOR)
    other_uni_teen = replace(teen, id=3, university_id="aitu")
    assert rules.can_pair(BASE, teen, "study", NOW)
    assert not rules.can_pair(BASE, teen, "friends", NOW)
    assert rules.can_pair(BASE, teen, "friends", NOW, minors_friends_with_adults=True)
    assert rules.can_pair(teen, replace(teen, id=4), "friends", NOW)
    assert not rules.can_pair(teen, other_uni_teen, "study", NOW)
    assert rules.can_pair(BASE, replace(MAN, university_id="aitu"), "study", NOW)


def test_not_verified_banned_hidden_or_no_profile_never_pairs():
    for bad in (
        replace(MAN, verified_until=None),
        replace(MAN, verified_until=datetime(2026, 12, 1)),
        replace(MAN, status="banned"),
        replace(MAN, hidden=True),
        replace(MAN, has_profile=False),
    ):
        for mode in rules.MODES:
            assert not rules.can_pair(BASE, bad, mode, NOW)
            assert not rules.can_pair(bad, BASE, mode, NOW)


def test_mode_must_be_on_for_both():
    assert not rules.can_pair(BASE, replace(MAN, study_on=False), "study", NOW)
    assert not rules.can_pair(replace(BASE, friends_on=False), MAN, "friends", NOW)


def test_can_pair_is_symmetric():
    rng = random.Random(3)
    for _ in range(3000):
        people = []
        for i in (1, 2):
            people.append(
                replace(
                    BASE,
                    id=i,
                    university_id=rng.choice(("nu", "aitu")),
                    birth_date=rng.choice((MINOR, date(2004, 1, 1), date(2008, 12, 14))),
                    hidden=rng.random() < 0.1,
                    verified_until=rng.choice((None, datetime(2027, 1, 1))),
                    no_dating=rng.random() < 0.1,
                    dating_confirmed=rng.random() < 0.8,
                    friends_on=rng.random() < 0.7,
                    study_on=rng.random() < 0.7,
                    dating_on=rng.random() < 0.7,
                    gender=rng.choice(rules.GENDERS),
                    interested_in=frozenset(rng.sample(rules.GENDERS, rng.randint(1, 3))),
                )
            )
        a, b = people
        for mode in rules.MODES:
            for flag in (False, True):
                assert rules.can_pair(a, b, mode, NOW, flag) == rules.can_pair(b, a, mode, NOW, flag)


def test_score_explains_itself():
    me = {"courses": "csci 151,math 161", "interests": "chess", "languages": "english", "program": "CS"}
    them = {"courses": "csci 151", "interests": "chess,music", "languages": "english", "program": "CS"}
    points, reasons = rules.score(me, them, "study")
    assert points > 0
    assert any("csci 151" in r for r in reasons)
