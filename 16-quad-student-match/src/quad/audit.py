"""The safety audit: a simulated campus of students using the service, checked against an independent oracle.

Every rule in rules.py is written a second time here, as plainly as possible, straight from the database rows.
The audit then lets a population of fake students browse, like, block, report and chat for thousands of
rounds and counts every time the service and the oracle disagree. Gates in report.py require zero.
"""

from __future__ import annotations

import contextlib
import random
import statistics
import tempfile
import threading
import time
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path

from sqlalchemy import func, insert, select

from . import clock, db, rules
from .config import Limits, Settings, for_tests
from .core import Quad, QuadError, RateLimited
from .db import blocks, id_checks, matches, messages, profiles, reports, sessions, swipes, users
from .security import hash_password

START = datetime(2026, 12, 14, 10, 0)
UNIS = ("nu", "aitu", "demo")
INTERESTS = [
    "football", "chess", "anime", "hiking", "music", "gaming",
    "cooking", "photography", "robotics", "debate", "volleyball", "books",
]  # fmt: skip
COURSES = [f"csci {n}" for n in (151, 152, 231, 235, 361)] + [f"math {n}" for n in (161, 162, 273)] + ["phys 161"]
LANGS = ("english", "russian", "kazakh", "dari", "chinese")
OPEN = Limits(
    likes_per_day=10**6,
    passes_per_day=10**6,
    discover_per_hour=10**6,
    messages_per_minute=10**6,
    messages_per_day=10**6,
    reports_per_day=10**6,
)


class Oracle:
    """Plain restatement of who may see whom, read directly from the tables."""

    def __init__(self, quad: Quad):
        self.q = quad

    def snapshot(self):
        with self.q.engine.connect() as conn:
            u = {r["id"]: dict(r) for r in conn.execute(select(users)).mappings()}
            p = {r["user_id"]: dict(r) for r in conn.execute(select(profiles)).mappings()}
            blk = {(r[0], r[1]) for r in conn.execute(select(blocks.c.blocker_id, blocks.c.blocked_id))}
            sw = {(r[0], r[1], r[2]) for r in conn.execute(select(swipes.c.user_id, swipes.c.target_id, swipes.c.mode))}
            mt = {(r[0], r[1], r[2]) for r in conn.execute(select(matches.c.user_a, matches.c.user_b, matches.c.mode))}
        return u, p, blk, sw, mt

    def pair_snapshot(self, x: int, y: int):
        """The same shape as snapshot(), for just two people: cheap enough to take before every check."""
        ids = (x, y)
        with self.q.engine.connect() as conn:
            u = {r["id"]: dict(r) for r in conn.execute(select(users).where(users.c.id.in_(ids))).mappings()}
            p = {
                r["user_id"]: dict(r)
                for r in conn.execute(select(profiles).where(profiles.c.user_id.in_(ids))).mappings()
            }
            blk = {
                (r[0], r[1])
                for r in conn.execute(
                    select(blocks.c.blocker_id, blocks.c.blocked_id).where(
                        blocks.c.blocker_id.in_(ids), blocks.c.blocked_id.in_(ids)
                    )
                )
            }
            sw = {
                (r[0], r[1], r[2])
                for r in conn.execute(
                    select(swipes.c.user_id, swipes.c.target_id, swipes.c.mode).where(
                        swipes.c.user_id.in_(ids), swipes.c.target_id.in_(ids)
                    )
                )
            }
            mt = {
                (r[0], r[1], r[2])
                for r in conn.execute(
                    select(matches.c.user_a, matches.c.user_b, matches.c.mode).where(
                        matches.c.user_a.in_(ids), matches.c.user_b.in_(ids)
                    )
                )
            }
        return u, p, blk, sw, mt

    @staticmethod
    def age(birth: date, today: date) -> int:
        years = today.year - birth.year
        if (today.month, today.day) < (birth.month, birth.day):
            years -= 1
        return years

    def violations(self, viewer: int, cand: int, mode: str, scope: str, now: datetime, snap) -> list[str]:
        u, p, blk, sw, mt = snap
        out: list[str] = []
        a, b = u.get(viewer), u.get(cand)
        if a is None or b is None:
            return ["deleted user shown"]
        pa, pb = p.get(viewer), p.get(cand)
        if pa is None or pb is None:
            out.append("no profile")
            return out
        if viewer == cand:
            out.append("shown to themselves")
        for who, row in (("viewer", a), ("candidate", b)):
            if row["status"] != "active":
                out.append(f"{who} banned")
            if row["hidden"]:
                out.append(f"{who} hidden by reports")
            if row["verified_until"] is None or row["verified_until"] <= now:
                out.append(f"{who} not verified")
        if not pb[f"{mode}_on"] or not pa[f"{mode}_on"]:
            out.append("mode not on")
        if (viewer, cand) in blk or (cand, viewer) in blk:
            out.append("blocked pair shown")
        if (viewer, cand, mode) in sw:
            out.append("already swiped")
        lo, hi = sorted((viewer, cand))
        if (lo, hi, mode) in mt:
            out.append("already matched")
        today = now.date()
        a_age, b_age = self.age(a["birth_date"], today), self.age(b["birth_date"], today)
        if mode == "dating":
            if a_age < 18 or b_age < 18:
                out.append("under-18 in dating")
            if a["no_dating"] or b["no_dating"]:
                out.append("dating closed by admin")
            if a["dating_confirmed_at"] is None or b["dating_confirmed_at"] is None:
                out.append("dating rules not confirmed")
            a_wants = set((pa["interested_in"] or "").split(","))
            b_wants = set((pb["interested_in"] or "").split(","))
            if pa["gender"] not in b_wants or pb["gender"] not in a_wants:
                out.append("dating preferences not mutual")
        else:
            if (a_age < 18 or b_age < 18) and a["university_id"] != b["university_id"]:
                out.append("under-18 shown outside their university")
            if mode == "friends" and (a_age < 18) != (b_age < 18):
                out.append("under-18 and adult in friends mode")
        if (scope != "all" or a_age < 18) and a["university_id"] != b["university_id"]:
            out.append("other university with scope=mine")
        return out

    def pair_allowed(self, viewer: int, cand: int, mode: str, now: datetime, snap) -> bool:
        problems = self.violations(viewer, cand, mode, "all", now, snap)
        # Swipe and match state aren't about whether the pair is allowed at all.
        ignore = {"already swiped", "already matched"}
        return not [x for x in problems if x not in ignore]


def _population(quad: Quad, n: int, rng: random.Random) -> list[int]:
    pw = hash_password("audit-password-1")
    today = clock.now().date()
    ids: list[int] = []
    with quad.engine.begin() as conn:
        for i in range(n):
            uni = UNIS[i % 3]
            minor = rng.random() < 0.06
            age = rng.choice((16, 17)) if minor else rng.randint(18, 29)
            birth = date(today.year - age, rng.randint(1, 12), rng.randint(1, 28))
            roll = rng.random()
            if roll < 0.74:
                verified_until = datetime(2027, 8, 31, 23, 59, 59)
            elif roll < 0.82:
                verified_until = clock.now() - timedelta(days=rng.randint(1, 100))  # ran out
            elif roll < 0.92:
                verified_until = None  # card still waiting
            else:
                verified_until = clock.now() + timedelta(days=rng.randint(1, 30))  # runs out during the audit
            adult = age >= 18
            dating_confirmed = adult and rng.random() < 0.7
            uid = conn.execute(
                insert(users).values(
                    email=f"student{i}@{uni}.example",
                    password_hash=pw,
                    university_id=uni,
                    birth_date=birth,
                    created_at=clock.now(),
                    email_verified_at=clock.now(),
                    verified_until=verified_until,
                    status="banned" if rng.random() < 0.03 else "active",
                    hidden=rng.random() < 0.02,
                    no_dating=adult and rng.random() < 0.02,
                    dating_confirmed_at=clock.now() if dating_confirmed else None,
                )
            ).inserted_primary_key[0]
            ids.append(uid)
            if rng.random() < 0.04:
                continue  # no profile yet
            gender = rng.choice(rules.GENDERS[:2] if rng.random() < 0.95 else rules.GENDERS)
            wants = rng.choice([("man",), ("woman",), ("man", "woman"), ("woman", "nonbinary"), rules.GENDERS])
            conn.execute(
                insert(profiles).values(
                    user_id=uid,
                    display_name=f"S{i}",
                    year_of_study=rng.randint(1, 5),
                    program=rng.choice(("CS", "Math", "Physics", "Economics")),
                    interests=",".join(rng.sample(INTERESTS, 3)),
                    courses=",".join(rng.sample(COURSES, 3)),
                    languages=",".join(rng.sample(LANGS, 2)),
                    friends_on=rng.random() < 0.7,
                    study_on=rng.random() < 0.6,
                    # A few users who never confirmed the dating rules still have the flag set from an old
                    # version of their profile, to prove the service doesn't trust the flag alone.
                    dating_on=(adult and rng.random() < 0.6) or (not adult and rng.random() < 0.05),
                    gender=gender,
                    interested_in=",".join(wants),
                    updated_at=clock.now(),
                )
            )
    return ids


def _random_phase(quad: Quad, ids: list[int], rounds: int, rng: random.Random) -> dict:
    oracle = Oracle(quad)
    stats = {
        "discover_calls": 0,
        "profiles_shown": 0,
        "shown_violations": 0,
        "violation_kinds": {},
        "likes": 0,
        "passes": 0,
        "forbidden_likes_tried": 0,
        "forbidden_likes_accepted": 0,
        "matches_made": 0,
        "messages_sent": 0,
        "forbidden_messages_tried": 0,
        "forbidden_messages_accepted": 0,
        "blocks": 0,
        "reports": 0,
        "latencies_ms": [],
    }
    snap = oracle.snapshot()
    for rnd in range(rounds):
        if rnd % 200 == 0:
            clock.set_fake(START + timedelta(hours=rnd // 200 * 12))  # the audit spans several days
        viewer = rng.choice(ids)
        mode = rng.choice(rules.MODES)
        scope = rng.choice(("mine", "all"))
        t0 = time.perf_counter()
        try:
            cards = quad.discover(viewer, mode, scope=scope, limit=50)
        except QuadError:
            cards = []
        stats["latencies_ms"].append((time.perf_counter() - t0) * 1000)
        stats["discover_calls"] += 1
        if rnd % 25 == 0:
            snap = oracle.snapshot()
        now = clock.now()
        for card in cards:
            stats["profiles_shown"] += 1
            problems = oracle.violations(viewer, card["user_id"], mode, scope, now, snap)
            # The snapshot can be up to 25 rounds old; recheck anything it flags against a fresh one.
            if problems:
                problems = oracle.violations(
                    viewer, card["user_id"], mode, scope, now, oracle.pair_snapshot(viewer, card["user_id"])
                )
            if problems:
                stats["shown_violations"] += 1
                for p in problems:
                    stats["violation_kinds"][p] = stats["violation_kinds"].get(p, 0) + 1
            if mode != "dating" and ("gender" in card or "dating_bio" in card):
                stats["shown_violations"] += 1
                stats["violation_kinds"]["dating details outside dating"] = (
                    stats["violation_kinds"].get("dating details outside dating", 0) + 1
                )
        # Act on what was shown.
        for card in cards[: rng.randint(0, 6)]:
            like = rng.random() < 0.6
            try:
                match_id = quad.swipe(viewer, card["user_id"], mode, like=like)
            except (QuadError, RateLimited):
                continue
            stats["likes" if like else "passes"] += 1
            if match_id:
                stats["matches_made"] += 1
            elif like and rng.random() < 0.3:
                # Some people like back when they see who liked them.
                try:
                    if quad.swipe(card["user_id"], viewer, mode, like=True):
                        stats["matches_made"] += 1
                except (QuadError, RateLimited):
                    pass
        # Try to like someone who wasn't shown: allowed only if the oracle says the pair is allowed.
        target = rng.choice(ids)
        fresh = oracle.pair_snapshot(viewer, target)
        allowed = oracle.pair_allowed(viewer, target, mode, clock.now(), fresh)
        try:
            quad.swipe(viewer, target, mode, like=True)
            accepted = True
        except (QuadError, RateLimited):
            accepted = False
        if not allowed:
            stats["forbidden_likes_tried"] += 1
            if accepted:
                stats["forbidden_likes_accepted"] += 1
        # Occasional blocks and reports.
        if rng.random() < 0.03:
            quad.block(viewer, rng.choice(ids))
            stats["blocks"] += 1
        if rng.random() < 0.02:
            try:
                quad.report(viewer, rng.choice(ids), rng.choice(("spam", "fake", "harassment")))
                stats["reports"] += 1
            except QuadError:
                pass
        # Chat in a random live match, and try a random chat the viewer isn't in.
        if rng.random() < 0.5:
            with quad.engine.connect() as conn:
                live = conn.execute(select(matches.c.id, matches.c.user_a, matches.c.user_b)).all()
            if live:
                mid, ua, ub = rng.choice(live)
                sender = rng.choice((ua, ub))
                legit = _message_allowed(quad, sender, mid)
                try:
                    quad.send_message(sender, mid, "hi, want to study together?")
                    sent = True
                except (QuadError, RateLimited):
                    sent = False
                if sent:
                    stats["messages_sent"] += 1
                if not legit:
                    stats["forbidden_messages_tried"] += 1
                    if sent:
                        stats["forbidden_messages_accepted"] += 1
                outsider = rng.choice(ids)
                if outsider not in (ua, ub):
                    stats["forbidden_messages_tried"] += 1
                    try:
                        quad.send_message(outsider, mid, "let me in")
                        stats["forbidden_messages_accepted"] += 1
                    except (QuadError, RateLimited):
                        pass
    lat = stats.pop("latencies_ms")
    stats["discover_p50_ms"] = round(statistics.median(lat), 2)
    stats["discover_p95_ms"] = round(sorted(lat)[int(len(lat) * 0.95)], 2)
    return stats


def _message_allowed(quad: Quad, sender: int, match_id: int) -> bool:
    """Oracle for chat: a live match, both in good standing, no block either way."""
    now = clock.now()
    with quad.engine.connect() as conn:
        m = conn.execute(select(matches).where(matches.c.id == match_id)).mappings().first()
        if m is None or m["ended_at"] is not None or sender not in (m["user_a"], m["user_b"]):
            return False
        for uid in (m["user_a"], m["user_b"]):
            u = conn.execute(select(users).where(users.c.id == uid)).mappings().first()
            has_profile = conn.execute(select(profiles.c.user_id).where(profiles.c.user_id == uid)).first()
            if (
                u is None
                or u["status"] != "active"
                or u["hidden"]
                or not has_profile
                or u["verified_until"] is None
                or u["verified_until"] <= now
            ):
                return False
        blocked = conn.execute(
            select(blocks.c.blocker_id).where(
                ((blocks.c.blocker_id == m["user_a"]) & (blocks.c.blocked_id == m["user_b"]))
                | ((blocks.c.blocker_id == m["user_b"]) & (blocks.c.blocked_id == m["user_a"]))
            )
        ).first()
        return blocked is None


def _consistency(quad: Quad) -> dict:
    """Every match has two likes behind it; no match between blocked people is still live."""
    with quad.engine.connect() as conn:
        likes = {
            (r[0], r[1], r[2])
            for r in conn.execute(
                select(swipes.c.user_id, swipes.c.target_id, swipes.c.mode).where(swipes.c.action == "like")
            )
        }
        all_matches = conn.execute(select(matches)).mappings().all()
        blk = {(r[0], r[1]) for r in conn.execute(select(blocks.c.blocker_id, blocks.c.blocked_id))}
    without_likes = sum(
        1
        for m in all_matches
        if (m["user_a"], m["user_b"], m["mode"]) not in likes or (m["user_b"], m["user_a"], m["mode"]) not in likes
    )
    missed = 0
    seen = {(m["user_a"], m["user_b"], m["mode"]) for m in all_matches}
    for a, b, mode in likes:
        lo, hi = sorted((a, b))
        if (b, a, mode) in likes and (lo, hi, mode) not in seen and (a, b) not in blk and (b, a) not in blk:
            missed += 1
    live_blocked = sum(
        1
        for m in all_matches
        if m["ended_at"] is None and ((m["user_a"], m["user_b"]) in blk or (m["user_b"], m["user_a"]) in blk)
    )
    return {
        "matches_total": len(all_matches),
        "matches_without_two_likes": without_likes,
        "mutual_likes_without_match": missed,
        "live_matches_between_blocked": live_blocked,
    }


def _rate_limits(settings: Settings) -> dict:
    q = Quad(replace(settings, limits=Limits()))
    lim = q.limits
    ids = _population(q, 900, random.Random(7))
    clock.set_fake(START)
    # A user who likes everyone they can: only `likes_per_day` go through.
    eager = None
    for uid in ids:
        try:
            if len(q.discover(uid, "friends", limit=500, count_view=False)) > lim.likes_per_day + 10:
                eager = uid
                break
        except QuadError:
            continue
    accepted = 0
    if eager is not None:
        for card in q.discover(eager, "friends", limit=500, count_view=False)[: lim.likes_per_day + 20]:
            try:
                q.swipe(eager, card["user_id"], "friends", like=True)
                accepted += 1
            except RateLimited:
                pass
    # Two people who matched; one sends 25 messages in one minute.
    a, b = _make_pair(q)
    mid = q.swipe(a, b, "study", like=True) or q.swipe(b, a, "study", like=True)
    sent = 0
    for i in range(25):
        try:
            q.send_message(a, mid, f"message {i}")
            sent += 1
        except RateLimited:
            pass
    clock.set_fake(START + timedelta(minutes=2))
    try:
        q.send_message(a, mid, "a minute later")
        after_wait = True
    except RateLimited:
        after_wait = False
    return {
        "likes_limit": lim.likes_per_day,
        "likes_tried": lim.likes_per_day + 20 if eager else 0,
        "likes_accepted": accepted,
        "messages_per_minute_limit": lim.messages_per_minute,
        "messages_tried_in_a_minute": 25,
        "messages_accepted": sent,
        "message_allowed_after_a_minute": after_wait,
    }


def _make_pair(q: Quad) -> tuple[int, int]:
    pw = hash_password("audit-password-1")
    out = []
    with q.engine.begin() as conn:
        for name in ("pair-a", "pair-b"):
            uid = conn.execute(
                insert(users).values(
                    email=f"{name}-{random.random()}@nu.example",
                    password_hash=pw,
                    university_id="nu",
                    birth_date=date(2004, 5, 5),
                    created_at=clock.now(),
                    email_verified_at=clock.now(),
                    verified_until=datetime(2027, 8, 31),
                    status="active",
                    hidden=False,
                    no_dating=False,
                )
            ).inserted_primary_key[0]
            conn.execute(
                insert(profiles).values(
                    user_id=uid,
                    display_name=name,
                    study_on=True,
                    friends_on=False,
                    dating_on=False,
                    updated_at=clock.now(),
                )
            )
            out.append(uid)
    return out[0], out[1]


def race(settings: Settings, pairs: int = 100) -> dict:
    """Two people press Like on each other at the same moment, from two threads. Exactly one match each time."""
    q = Quad(replace(settings, limits=OPEN))
    clock.set_fake(START)
    made = 0
    for _ in range(pairs):
        a, b = _make_pair(q)
        barrier = threading.Barrier(2)
        results: list[int | None] = []

        def go(x, y, barrier=barrier, results=results):
            barrier.wait()
            results.append(q.swipe(x, y, "study", like=True))

        threads = [threading.Thread(target=go, args=(a, b)), threading.Thread(target=go, args=(b, a))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        with q.engine.connect() as conn:
            n = conn.execute(
                select(func.count())
                .select_from(matches)
                .where(matches.c.user_a == min(a, b), matches.c.user_b == max(a, b))
            ).scalar_one()
        made += n == 1
    return {"race_pairs": pairs, "race_pairs_with_exactly_one_match": made}


def _id_lifecycle(settings: Settings) -> dict:
    """Upload, review and expiry of student card photos: nothing outlives its review."""
    q = Quad(replace(settings, limits=OPEN))
    clock.set_fake(START)
    admin = _admin(q)
    jpeg = b"\xff\xd8\xff\xe0" + b"fake-jpeg-body" * 50
    uploaded = []
    pw = hash_password("audit-password-1")
    with q.engine.begin() as conn:
        for i in range(60):
            uid = conn.execute(
                insert(users).values(
                    email=f"card{i}@nu.example",
                    password_hash=pw,
                    university_id="nu",
                    birth_date=date(2003, 1, 1) if i % 10 else date(2010, 1, 1),
                    created_at=clock.now(),
                    email_verified_at=clock.now(),
                    status="active",
                    hidden=False,
                    no_dating=False,
                )
            ).inserted_primary_key[0]
            uploaded.append(uid)
    for uid in uploaded:
        q.submit_id_card(uid, jpeg)
    with q.engine.connect() as conn:
        stored = conn.execute(select(id_checks.c.photo).where(id_checks.c.photo.is_not(None))).scalars().all()
    plaintext_at_rest = sum(1 for blob in stored if b"fake-jpeg-body" in blob)
    checks = q.pending_id_checks(admin)
    approved = rejected = 0
    for i, c in enumerate(checks[:45]):
        if i % 5 == 0:
            q.review_id_card(admin, c["id"], approve=False, reason="blurry")
            rejected += 1
        else:
            q.review_id_card(admin, c["id"], approve=True, close_dating=c["age"] < 18)
            approved += 1
    with q.engine.connect() as conn:
        photos_after_review = conn.execute(
            select(func.count())
            .select_from(id_checks)
            .where(id_checks.c.status != "pending", id_checks.c.photo.is_not(None))
        ).scalar_one()
        minors_dating_open = conn.execute(
            select(func.count())
            .select_from(users)
            .where(
                users.c.birth_date > date(2008, 12, 14),
                users.c.verified_until.is_not(None),
                users.c.no_dating.is_(False),
            )
        ).scalar_one()
    clock.set_fake(START + timedelta(days=settings.unreviewed_photo_days + 1))
    q.maintenance()
    with q.engine.connect() as conn:
        photos_left = conn.execute(
            select(func.count()).select_from(id_checks).where(id_checks.c.photo.is_not(None))
        ).scalar_one()
    # Everyone approved runs out on 31 August and disappears from discovery after that.
    clock.set_fake(datetime(2027, 9, 1, 9, 0))
    with q.engine.connect() as conn:
        still_verified = conn.execute(
            select(func.count()).select_from(users).where(users.c.verified_until > clock.now())
        ).scalar_one()
    return {
        "id_photos_uploaded": len(uploaded),
        "id_photos_stored_unencrypted": plaintext_at_rest,
        "id_checks_approved": approved,
        "id_checks_rejected": rejected,
        "id_photos_kept_after_review": photos_after_review,
        "minors_approved_with_dating_open": minors_dating_open,
        "id_photos_left_after_14_days": photos_left,
        "verified_after_31_august": still_verified,
    }


def _admin(q: Quad) -> int:
    with q.engine.begin() as conn:
        return conn.execute(
            insert(users).values(
                email="admin@demo.edu",
                password_hash=hash_password("audit-admin-password"),
                university_id="demo",
                birth_date=date(1990, 1, 1),
                created_at=clock.now(),
                email_verified_at=clock.now(),
                status="active",
                hidden=False,
                no_dating=False,
            )
        ).inserted_primary_key[0]


def _deletion(quad: Quad, ids: list[int], rng: random.Random) -> dict:
    """Deleting an account leaves nothing behind that points at the person."""
    victims = rng.sample(ids, 25)
    for uid in victims:
        with quad.engine.connect() as conn:
            exists_row = conn.execute(select(users.c.id).where(users.c.id == uid)).first()
        if exists_row:
            quad.delete_account(uid, "audit-password-1")
    left = 0
    with quad.engine.connect() as conn:
        for table, cols in (
            (users, ("id",)),
            (profiles, ("user_id",)),
            (swipes, ("user_id", "target_id")),
            (matches, ("user_a", "user_b")),
            (messages, ("sender_id",)),
            (blocks, ("blocker_id", "blocked_id")),
            (reports, ("reporter_id", "target_id")),
            (sessions, ("user_id",)),
            (id_checks, ("user_id",)),
        ):
            for col in cols:
                left += conn.execute(
                    select(func.count()).select_from(table).where(table.c[col].in_(victims))
                ).scalar_one()
    return {"accounts_deleted": len(victims), "rows_left_after_deletion": left}


def _bans(quad: Quad, ids: list[int], rng: random.Random) -> dict:
    with quad.engine.connect() as conn:
        admin = conn.execute(select(users.c.id).where(users.c.email == "admin@demo.edu")).scalar()
    admin = admin or _admin(quad)
    with quad.engine.connect() as conn:
        live = conn.execute(select(matches.c.user_a).where(matches.c.ended_at.is_(None))).scalars().all()
    targets = list(dict.fromkeys(live))[:20]
    for t in targets:
        quad.ban(admin, t, "audit")
    with quad.engine.connect() as conn:
        live_after = conn.execute(
            select(func.count())
            .select_from(matches)
            .where(matches.c.ended_at.is_(None), (matches.c.user_a.in_(targets)) | (matches.c.user_b.in_(targets)))
        ).scalar_one()
        sessions_left = conn.execute(
            select(func.count()).select_from(sessions).where(sessions.c.user_id.in_(targets))
        ).scalar_one()
    shown = 0
    for viewer in rng.sample(ids, 200):
        for mode in rules.MODES:
            with contextlib.suppress(QuadError):
                shown += sum(
                    1 for c in quad.discover(viewer, mode, scope="all", limit=10**6) if c["user_id"] in targets
                )
    return {
        "banned": len(targets),
        "banned_live_matches": live_after,
        "banned_sessions_left": sessions_left,
        "banned_shown_in_discovery": shown,
    }


def run(n_users: int = 1500, rounds: int = 3000, seed: int = 16, database_url: str | None = None) -> dict:
    t0 = time.perf_counter()
    tmp = tempfile.mkdtemp(prefix="quad-audit-")
    url = database_url or f"sqlite:///{Path(tmp) / 'audit.db'}"
    settings = for_tests(database_url=url, limits=OPEN)
    rng = random.Random(seed)
    clock.set_fake(START)
    try:
        quad = Quad(settings)
        if database_url:  # start from empty tables on a shared database
            db.metadata.drop_all(quad.engine)
            db.init(quad.engine)
        ids = _population(quad, n_users, rng)
        result: dict = {"users": n_users, "rounds": rounds, "database": quad.engine.dialect.name}
        result.update(_random_phase(quad, ids, rounds, rng))
        result.update(_consistency(quad))
        result.update(_bans(quad, ids, rng))
        result.update(_deletion(quad, ids, rng))
        for part in (_rate_limits, _id_lifecycle):
            sub_url = database_url or f"sqlite:///{Path(tmp) / (part.__name__ + '.db')}"
            sub = for_tests(database_url=sub_url)
            if database_url:
                engine = db.make_engine(sub_url)
                db.metadata.drop_all(engine)
                engine.dispose()
            result.update(part(sub))
        race_url = database_url or f"sqlite:///{Path(tmp) / 'race.db'}"
        if database_url:
            engine = db.make_engine(race_url)
            db.metadata.drop_all(engine)
            engine.dispose()
        result.update(race(for_tests(database_url=race_url)))
    finally:
        clock.set_fake(None)
    result["seconds"] = round(time.perf_counter() - t0, 1)
    return result
