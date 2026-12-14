from datetime import date, datetime, timedelta

import pytest
from conftest import JPEG, NOW, make_admin, make_user, user_row
from sqlalchemy import func, select

from quad import clock
from quad.core import QuadError, RateLimited
from quad.db import id_checks, matches, messages, sessions


# ---------------------------------------------------------------- accounts
def test_signup_needs_a_listed_university_email(quad):
    with pytest.raises(QuadError, match="university email"):
        quad.signup("me@gmail.com", "correct horse battery", date(2004, 1, 1))
    with pytest.raises(QuadError, match="10 characters"):
        quad.signup("me@demo.edu", "short", date(2004, 1, 1))


def test_demo_university_is_closed_outside_dev_mode(settings):
    from dataclasses import replace

    from quad.core import Quad

    q = Quad(replace(settings, dev_mode=False))
    with pytest.raises(QuadError, match="isn't on Quad"):
        q.signup("me@demo.edu", "correct horse battery", date(2004, 1, 1))


def test_signup_with_a_taken_email_looks_the_same_and_warns_the_owner(quad):
    make_user(quad, "aru@demo.edu")
    before = len(quad.mailer.outbox)
    quad.signup("aru@demo.edu", "another password 1", date(2004, 1, 1), ip="x")  # no error, no hint
    to, subject, _ = quad.mailer.outbox[-1]
    assert len(quad.mailer.outbox) == before + 1
    assert to == "aru@demo.edu" and "tried to sign up" in subject
    token, _ = quad.login("aru@demo.edu", "correct horse battery")  # the old password still works
    assert token


def test_email_code_wrong_attempts_lock_the_code(quad):
    quad.signup("dana@demo.edu", "correct horse battery", date(2004, 1, 1))
    good = quad.mailer.last_code("dana@demo.edu")
    wrong = "000000" if good != "000000" else "111111"
    for _ in range(5):
        with pytest.raises(QuadError):
            quad.verify_email("dana@demo.edu", wrong)
    with pytest.raises(QuadError):
        quad.verify_email("dana@demo.edu", good)  # locked after 5 tries; a new code is needed
    quad.resend_code("dana@demo.edu")
    assert quad.verify_email("dana@demo.edu", quad.mailer.last_code("dana@demo.edu"))


def test_codes_expire(quad):
    quad.signup("dana@demo.edu", "correct horse battery", date(2004, 1, 1))
    code = quad.mailer.last_code("dana@demo.edu")
    clock.set_fake(NOW + timedelta(minutes=31))
    with pytest.raises(QuadError):
        quad.verify_email("dana@demo.edu", code)


def test_codes_are_not_stored_in_plain_text(quad):
    from quad.db import email_codes

    quad.signup("dana@demo.edu", "correct horse battery", date(2004, 1, 1))
    code = quad.mailer.last_code("dana@demo.edu")
    with quad.engine.connect() as conn:
        stored = conn.execute(select(email_codes.c.code_hash)).scalar_one()
    assert code not in stored


def test_login_gives_one_message_for_unknown_email_and_wrong_password(quad):
    make_user(quad, "aru@demo.edu")
    with pytest.raises(QuadError) as a:
        quad.login("aru@demo.edu", "wrong password!!")
    with pytest.raises(QuadError) as b:
        quad.login("nobody@demo.edu", "wrong password!!")
    assert str(a.value) == str(b.value)


def test_login_is_rate_limited_per_email(quad):
    make_user(quad, "aru@demo.edu")
    for _ in range(10):
        with pytest.raises(QuadError):
            quad.login("aru@demo.edu", "wrong password!!", ip=f"ip{_}")
    with pytest.raises(RateLimited):
        quad.login("aru@demo.edu", "correct horse battery", ip="new")


def test_password_reset_logs_out_everywhere(quad):
    uid = make_user(quad, "aru@demo.edu")
    token, _ = quad.login("aru@demo.edu", "correct horse battery")
    quad.request_reset("aru@demo.edu")
    quad.reset_password("aru@demo.edu", quad.mailer.last_code("aru@demo.edu"), "a brand new password")
    assert quad.session(token) is None
    assert quad.login("aru@demo.edu", "a brand new password")[1] == uid


def test_reset_for_unknown_email_sends_nothing(quad):
    quad.request_reset("ghost@demo.edu")
    assert quad.mailer.outbox == []


# ---------------------------------------------------------------- student card check
def test_card_upload_only_accepts_real_images_under_the_size_limit(quad):
    quad.signup("aru@demo.edu", "correct horse battery", date(2004, 1, 1))
    uid = quad.verify_email("aru@demo.edu", quad.mailer.last_code("aru@demo.edu"))
    with pytest.raises(QuadError, match="JPEG"):
        quad.submit_id_card(uid, b"%PDF-1.7 not an image")
    with pytest.raises(QuadError, match="too big"):
        quad.submit_id_card(uid, b"\xff\xd8\xff" + b"0" * (6 * 1024 * 1024))
    quad.submit_id_card(uid, JPEG)
    assert quad.status(uid).id_status == "pending"
    assert not quad.status(uid).verified


def test_review_deletes_the_photo_either_way_and_sets_expiry(quad):
    admin = make_admin(quad)
    ids = []
    for name in ("aru", "dana"):
        quad.signup(f"{name}@demo.edu", "correct horse battery", date(2004, 1, 1), ip=name)
        uid = quad.verify_email(f"{name}@demo.edu", quad.mailer.last_code(f"{name}@demo.edu"))
        quad.submit_id_card(uid, JPEG)
        ids.append(uid)
    checks = quad.pending_id_checks(admin)
    photo, mime = quad.id_photo(admin, checks[0]["id"])
    assert photo == JPEG and mime == "image/jpeg"
    quad.review_id_card(admin, checks[0]["id"], approve=True, valid_until=date(2027, 6, 30))
    quad.review_id_card(admin, checks[1]["id"], approve=False, reason="blurry")
    with quad.engine.connect() as conn:
        assert conn.execute(select(func.count()).where(id_checks.c.photo.is_not(None))).scalar_one() == 0
    approved, rejected = quad.status(ids[0]), quad.status(ids[1])
    assert approved.verified and approved.verified_until.date() == date(2027, 6, 30)
    assert not rejected.verified and rejected.id_reason == "blurry"
    assert quad.id_photo(admin, checks[0]["id"]) is None


def test_approval_never_outlives_the_yearly_cutoff(quad):
    admin = make_admin(quad)
    quad.signup("aru@demo.edu", "correct horse battery", date(2004, 1, 1))
    uid = quad.verify_email("aru@demo.edu", quad.mailer.last_code("aru@demo.edu"))
    quad.submit_id_card(uid, JPEG)
    quad.review_id_card(admin, quad.pending_id_checks(admin)[0]["id"], approve=True, valid_until=date(2030, 1, 1))
    assert quad.status(uid).verified_until.date() == date(2027, 8, 31)


def test_only_admins_review(quad):
    uid = make_user(quad, "aru@demo.edu")
    with pytest.raises(QuadError, match="Admins only"):
        quad.pending_id_checks(uid)


def test_unreviewed_photos_are_deleted_after_14_days(quad):
    quad.signup("aru@demo.edu", "correct horse battery", date(2004, 1, 1))
    uid = quad.verify_email("aru@demo.edu", quad.mailer.last_code("aru@demo.edu"))
    quad.submit_id_card(uid, JPEG)
    clock.set_fake(NOW + timedelta(days=15))
    assert quad.maintenance()["expired_id_photos"] == 1
    assert quad.status(uid).id_status == "expired"


def test_photos_are_encrypted_at_rest(quad):
    quad.signup("aru@demo.edu", "correct horse battery", date(2004, 1, 1))
    uid = quad.verify_email("aru@demo.edu", quad.mailer.last_code("aru@demo.edu"))
    quad.submit_id_card(uid, JPEG)
    with quad.engine.connect() as conn:
        blob = conn.execute(select(id_checks.c.photo)).scalar_one()
    assert b"card" not in blob


# ---------------------------------------------------------------- discovery and matching
def test_unverified_users_can_neither_browse_nor_be_seen(quad):
    a = make_user(quad, "aru@demo.edu")
    b = make_user(quad, "dana@demo.edu", verified=False)
    assert [c["user_id"] for c in quad.discover(a, "friends")] == []
    with pytest.raises(QuadError, match="verifying"):
        quad.discover(b, "friends")
    with pytest.raises(QuadError):
        quad.swipe(a, b, "friends", like=True)


def test_mutual_like_makes_one_match_and_opens_chat(quad):
    a = make_user(quad, "aru@demo.edu", profile={"courses": "csci 151"})
    b = make_user(quad, "dana@demo.edu", profile={"courses": "csci 151"})
    card = quad.discover(a, "study")[0]
    assert card["user_id"] == b and "csci 151" in card["reasons"][0]
    with pytest.raises(QuadError):
        quad.send_message(a, 1, "hi")  # no match yet
    assert quad.swipe(a, b, "study", like=True) is None
    match_id = quad.swipe(b, a, "study", like=True)
    assert match_id
    quad.send_message(a, match_id, "want to do the csci 151 lab together?")
    chat = quad.chat(b, match_id)
    assert chat["messages"][0]["body"].startswith("want to")
    assert quad.discover(a, "study") == []  # matched people don't show again


def test_dating_is_closed_to_under_18s_and_kept_separate(quad):
    adult = make_user(quad, "aru@demo.edu", dating=True)
    teen = make_user(quad, "teen@demo.edu", birth=date(2009, 6, 1))
    with pytest.raises(QuadError, match="18"):
        quad.confirm_dating(teen)
    with pytest.raises(QuadError, match="18"):
        quad.save_profile(teen, {"display_name": "Teen", "dating_on": "1", "gender": "man", "interested_in": "woman"})
    quad.save_profile(
        adult,
        {
            "display_name": "Aru",
            "friends_on": "1",
            "dating_on": "1",
            "gender": "woman",
            "interested_in": "man",
            "dating_bio": "coffee?",
        },
    )
    other = make_user(
        quad, "timur@demo.edu", dating=True,
        profile={"dating_on": "1", "gender": "man", "interested_in": "woman"},
    )  # fmt: skip
    dating = quad.discover(other, "dating")
    assert [c["user_id"] for c in dating] == [adult] and dating[0]["dating_bio"] == "coffee?"
    friends = quad.discover(other, "friends")
    assert all("dating_bio" not in c and "gender" not in c for c in friends)
    assert teen not in [c["user_id"] for c in friends]  # under-18s meet adults only in study mode


def test_blocking_ends_the_match_and_hides_both_ways(quad):
    a = make_user(quad, "aru@demo.edu")
    b = make_user(quad, "dana@demo.edu")
    quad.swipe(a, b, "friends", like=True)
    mid = quad.swipe(b, a, "friends", like=True)
    quad.block(b, a)
    with pytest.raises(QuadError):
        quad.send_message(a, mid, "hello?")
    assert quad.my_matches(a) == []
    assert quad.discover(a, "study") == [] and quad.discover(b, "study") == []


def test_like_and_message_limits(quad, settings):
    a = make_user(quad, "aru@demo.edu")
    b = make_user(quad, "dana@demo.edu")
    quad.swipe(a, b, "friends", like=True)
    mid = quad.swipe(b, a, "friends", like=True)
    for i in range(settings.limits.messages_per_minute):
        quad.send_message(a, mid, f"m{i}")
    with pytest.raises(RateLimited):
        quad.send_message(a, mid, "one too many")
    clock.set_fake(NOW + timedelta(minutes=2))
    quad.send_message(a, mid, "fine now")


def test_messages_are_capped_and_not_empty(quad):
    a = make_user(quad, "aru@demo.edu")
    b = make_user(quad, "dana@demo.edu")
    quad.swipe(a, b, "friends", like=True)
    mid = quad.swipe(b, a, "friends", like=True)
    with pytest.raises(QuadError):
        quad.send_message(a, mid, "   ")
    with pytest.raises(QuadError):
        quad.send_message(a, mid, "x" * 1001)


def test_chat_stops_when_verification_runs_out(quad):
    a = make_user(quad, "aru@demo.edu")
    b = make_user(quad, "dana@demo.edu")
    quad.swipe(a, b, "friends", like=True)
    mid = quad.swipe(b, a, "friends", like=True)
    clock.set_fake(datetime(2027, 9, 1, 9, 0))
    with pytest.raises(QuadError, match="verified"):
        quad.send_message(a, mid, "still there?")


# ---------------------------------------------------------------- reports and moderation
def test_three_reporters_hide_a_profile_until_review(quad):
    target = make_user(quad, "spam@demo.edu")
    viewer = make_user(quad, "viewer@demo.edu")
    for i in range(3):
        r = make_user(quad, f"r{i}@demo.edu")
        quad.report(r, target, "spam")
    assert target not in [c["user_id"] for c in quad.discover(viewer, "friends")]
    admin = make_admin(quad)
    for rep in quad.open_reports(admin):
        quad.resolve_report(admin, rep["id"], "dismiss")
    assert target in [c["user_id"] for c in quad.discover(viewer, "friends")]


def test_underage_report_removes_from_dating_at_once(quad):
    a = make_user(
        quad, "aru@demo.edu", dating=True, profile={"dating_on": "1", "gender": "woman", "interested_in": "man"}
    )
    b = make_user(
        quad, "timur@demo.edu", dating=True, profile={"dating_on": "1", "gender": "man", "interested_in": "woman"}
    )
    quad.swipe(a, b, "dating", like=True)
    mid = quad.swipe(b, a, "dating", like=True)
    quad.report(a, b, "underage", "says they are 16", match_id=mid)
    assert user_row(quad, b)["hidden"]
    assert quad.get_profile(b)["dating_on"] is False
    assert quad.my_matches(a) == []
    admin = make_admin(quad)
    rep = quad.open_reports(admin)[0]
    assert quad.reported_chat(admin, rep["id"]) == []  # no messages were sent
    quad.resolve_report(admin, rep["id"], "close_dating")
    assert user_row(quad, b)["no_dating"]
    with pytest.raises(QuadError):
        quad.save_profile(b, {"display_name": "T", "dating_on": "1", "gender": "man", "interested_in": "woman"})


def test_admin_can_read_only_the_reported_chat(quad):
    a = make_user(quad, "aru@demo.edu")
    b = make_user(quad, "dana@demo.edu")
    c = make_user(quad, "timur@demo.edu")
    quad.swipe(a, b, "friends", like=True)
    m1 = quad.swipe(b, a, "friends", like=True)
    quad.swipe(b, c, "friends", like=True)
    m2 = quad.swipe(c, b, "friends", like=True)
    quad.send_message(b, m1, "rude message")
    quad.send_message(b, m2, "private chat with timur")
    quad.report(a, b, "harassment", match_id=m1)
    admin = make_admin(quad)
    rep = quad.open_reports(admin)[0]
    bodies = [m["body"] for m in quad.reported_chat(admin, rep["id"])]
    assert bodies == ["rude message"]


def test_ban_logs_out_and_ends_matches(quad):
    a = make_user(quad, "aru@demo.edu")
    b = make_user(quad, "dana@demo.edu")
    quad.swipe(a, b, "friends", like=True)
    quad.swipe(b, a, "friends", like=True)
    token, _ = quad.login("dana@demo.edu", "correct horse battery")
    admin = make_admin(quad)
    quad.ban(admin, b, "harassment")
    assert quad.session(token) is None
    assert quad.my_matches(a) == []
    with pytest.raises(QuadError, match="closed"):
        quad.login("dana@demo.edu", "correct horse battery")


def test_delete_account_removes_everything(quad):
    a = make_user(quad, "aru@demo.edu")
    b = make_user(quad, "dana@demo.edu")
    quad.swipe(a, b, "friends", like=True)
    mid = quad.swipe(b, a, "friends", like=True)
    quad.send_message(a, mid, "hi")
    quad.login("aru@demo.edu", "correct horse battery")
    with pytest.raises(QuadError):
        quad.delete_account(a, "wrong")
    quad.delete_account(a, "correct horse battery")
    with quad.engine.connect() as conn:
        for table in (matches, messages, sessions):
            assert conn.execute(select(func.count()).select_from(table)).scalar_one() == 0
    assert quad.my_matches(b) == []


def test_unconfirmed_accounts_are_removed_after_a_week(quad):
    quad.signup("ghost@demo.edu", "correct horse battery", date(2004, 1, 1))
    clock.set_fake(NOW + timedelta(days=8))
    assert quad.maintenance()["deleted_unconfirmed_accounts"] == 1
