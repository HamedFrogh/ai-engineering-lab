"""Accounts, minutes, refunds, orders and job leases, straight against the store (no ffmpeg needed)."""

from __future__ import annotations

import threading
from datetime import timedelta
from pathlib import Path

import pytest
from conftest import PASSWORD

from reelsmith import clock
from reelsmith.media import VideoInfo
from reelsmith.store import NoMinutes, NotFound, Store, StoreError, charge_for


def info(seconds: float) -> VideoInfo:
    return VideoInfo(duration=seconds, width=640, height=360, fps=25.0, has_audio=True, has_video=True)


def upload(tmp_path: Path, name: str = "v") -> Path:
    p = tmp_path / f"{name}.mp4"
    p.write_bytes(b"not really a video")
    return p


def new_project(store: Store, uid: int, tmp_path: Path, seconds: float = 300, **kw) -> str:
    return store.create_project(uid, "Talk", upload(tmp_path, f"v{seconds}{kw}"), ".mp4", info(seconds), **kw)


def test_charge_rounds_up_to_whole_minutes():
    assert charge_for(1) == 60
    assert charge_for(60) == 60
    assert charge_for(61) == 120
    assert charge_for(599.9) == 600


def test_signup_gives_free_minutes_once(store, uid):
    assert store.balance(uid) == 15 * 60
    with pytest.raises(StoreError):
        store.signup("ANA@example.com", PASSWORD)  # same email, any case
    assert store.balance(uid) == 15 * 60


def test_signup_rejects_bad_input(store):
    with pytest.raises(StoreError):
        store.signup("not-an-email", PASSWORD)
    with pytest.raises(StoreError):
        store.signup("bo@example.com", "short")


def test_login_and_sessions(store, uid):
    with pytest.raises(StoreError):
        store.login("ana@example.com", "wrong password here")
    token, csrf = store.login("ana@example.com", PASSWORD)
    row, csrf2 = store.session(token)
    assert row.id == uid and csrf2 == csrf
    store.logout(token)
    assert store.session(token) is None


def test_change_password_signs_out_other_sessions(store, uid):
    token, _ = store.login("ana@example.com", PASSWORD)
    store.change_password(uid, PASSWORD, "a brand new passphrase")
    assert store.session(token) is None
    store.login("ana@example.com", "a brand new passphrase")


def test_upload_is_charged_and_refunded_when_deleted_before_work(store, uid, tmp_path):
    pid = new_project(store, uid, tmp_path, seconds=301)  # 6 minutes
    assert store.balance(uid) == 9 * 60
    assert (store.folder(pid) / "source.mp4").exists()
    store.delete_project(uid, pid)
    assert store.balance(uid) == 15 * 60
    assert not store.folder(pid).exists() or not any(store.folder(pid).iterdir())


def test_not_enough_minutes_charges_nothing_and_keeps_no_file(store, uid, tmp_path):
    with pytest.raises(NoMinutes) as e:
        new_project(store, uid, tmp_path, seconds=20 * 60)
    assert (e.value.needed, e.value.have) == (20, 15)
    assert store.balance(uid) == 15 * 60
    assert store.projects(uid) == []


def test_use_only_the_first_minutes(store, uid, tmp_path):
    pid = new_project(store, uid, tmp_path, seconds=40 * 60, use_minutes=10)
    assert store.project(uid, pid)["duration"] == 600
    assert store.balance(uid) == 5 * 60


def test_people_cannot_see_each_others_things(store, uid, tmp_path):
    other = store.signup("bo@example.com", PASSWORD)
    pid = new_project(store, uid, tmp_path)
    with pytest.raises(NotFound):
        store.project(other, pid)
    with pytest.raises(NotFound):
        store.delete_project(other, pid)
    with pytest.raises(NotFound):
        store.source_path(other, pid)
    assert store.projects(other) == []
    oid = store.create_order(uid, "starter", "kaspi")
    with pytest.raises(NotFound):
        store.order(other, oid)
    with pytest.raises(StoreError):
        store.claim_paid(other, oid, "Bo B.")


def test_failed_job_is_refunded_once_and_retry_charges_again(store, uid, tmp_path):
    pid = new_project(store, uid, tmp_path, seconds=120)
    assert store.balance(uid) == 13 * 60
    job = store.claim_project()
    assert job["id"] == pid
    store.fail_project(pid, "no speech", retry=False)
    assert store.project(uid, pid)["status"] == "error"
    assert store.balance(uid) == 15 * 60
    store.fail_project(pid, "no speech", retry=False)  # a second report changes nothing
    assert store.balance(uid) == 15 * 60

    store.retry(uid, pid)
    assert store.balance(uid) == 13 * 60
    store.claim_project()
    store.fail_project(pid, "again", retry=False)
    assert store.balance(uid) == 15 * 60  # the second round has its own refund
    refs = [r["ref"] for r in store.history(uid)]
    assert f"analyze:{pid}:r1" in refs and f"refund:{pid}:r1" in refs
    with pytest.raises(StoreError):
        store.retry(uid, store.projects(uid)[0]["id"] + "x")


def test_retry_needs_minutes(store, uid, tmp_path):
    pid = new_project(store, uid, tmp_path, seconds=600)
    store.claim_project()
    store.fail_project(pid, "broken", retry=False)
    new_project(store, uid, tmp_path, seconds=660)  # spends 11 of the 15 again
    with pytest.raises(NoMinutes):
        store.retry(uid, pid)


def test_crashed_worker_lease_is_picked_up_and_gives_up_after_three_tries(store, uid, tmp_path):
    t0 = clock.now()
    clock.set_fake(t0)
    pid = new_project(store, uid, tmp_path, seconds=120)
    assert store.claim_project()["attempt"] == 1
    assert store.claim_project() is None  # leased
    for attempt in (2, 3):
        t0 += timedelta(seconds=store.settings.lease_seconds + 1)
        clock.set_fake(t0)
        assert store.claim_project()["attempt"] == attempt
    t0 += timedelta(seconds=store.settings.lease_seconds + 1)
    clock.set_fake(t0)
    assert store.claim_project() is None
    assert store.project(uid, pid)["status"] == "error"
    assert store.balance(uid) == 15 * 60


def test_exhausted_job_does_not_block_the_next_one(store, uid, tmp_path):
    t0 = clock.now()
    clock.set_fake(t0)
    first = new_project(store, uid, tmp_path, seconds=120)
    for _ in range(3):
        store.claim_project()
        t0 += timedelta(seconds=store.settings.lease_seconds + 1)
        clock.set_fake(t0)
    second = new_project(store, uid, tmp_path, seconds=180)
    job = store.claim_project()
    assert job["id"] == second
    assert store.project(uid, first)["status"] == "error"


def test_orders_flow_and_double_approval_adds_once(store, uid):
    admin = store.signup("admin@example.com", PASSWORD)
    oid = store.create_order(uid, "starter", "kaspi")
    o = store.order(uid, oid)
    assert o["amount"] == 4900 and o["currency"] == "KZT" and o["reference"].startswith("RS-")
    with pytest.raises(StoreError):
        store.claim_paid(uid, oid, "")
    store.claim_paid(uid, oid, "Ana A., card 1234")
    with pytest.raises(StoreError):
        store.cancel_order(uid, oid)  # marked paid: only the owner of the site can decide now
    assert store.approve(admin, oid) is True
    assert store.approve(admin, oid) is False
    assert store.balance(uid) == (15 + 120) * 60
    assert store.stats()["revenue"] == {"KZT": 4900}
    with pytest.raises(StoreError):
        store.reject(admin, oid, "too late")


def test_order_rules(store, uid):
    with pytest.raises(StoreError):
        store.create_order(uid, "nope", "kaspi")
    with pytest.raises(StoreError):
        store.create_order(uid, "pro", "paypal")
    usd = store.order(uid, store.create_order(uid, "pro", "international"))
    assert (usd["amount"], usd["currency"]) == (29, "USD")
    store.create_order(uid, "starter", "kaspi")
    store.create_order(uid, "starter", "kaspi")
    with pytest.raises(StoreError):
        store.create_order(uid, "starter", "kaspi")  # three open orders at most
    store.cancel_order(uid, usd["id"])
    store.create_order(uid, "starter", "kaspi")


def test_payment_method_must_be_set_up(settings, tmp_path):
    settings.pay_kaspi = ""
    store = Store(settings)
    uid = store.signup("ana@example.com", PASSWORD)
    with pytest.raises(StoreError):
        store.create_order(uid, "starter", "kaspi")


def test_rejected_order_adds_nothing(store, uid):
    admin = store.signup("admin@example.com", PASSWORD)
    oid = store.create_order(uid, "agency", "international")
    store.claim_paid(uid, oid, "Wise from Ana")
    store.reject(admin, oid, "no payment arrived")
    with pytest.raises(StoreError):
        store.approve(admin, oid)
    assert store.balance(uid) == 15 * 60


def test_grant_and_disable(store, uid):
    admin = store.signup("admin@example.com", PASSWORD)
    store.grant(admin, uid, 30, "Thanks for the feedback")
    assert store.balance(uid) == 45 * 60
    with pytest.raises(StoreError):
        store.grant(admin, uid, 0, "")
    token, _ = store.login("ana@example.com", PASSWORD)
    store.set_disabled(uid, True)
    assert store.session(token) is None
    with pytest.raises(StoreError):
        store.login("ana@example.com", PASSWORD)


def test_admins_come_from_settings(store):
    admin = store.signup("admin@example.com", PASSWORD)
    token, _ = store.login("admin@example.com", PASSWORD)
    row, _ = store.session(token)
    assert row.id == admin and row.is_admin


def test_parallel_uploads_never_overspend(store, uid, tmp_path):
    """Ten uploads at once of 2 minutes each with 15 minutes in the account: exactly 7 go through."""
    files = [upload(tmp_path, f"p{i}") for i in range(10)]
    results: list[str] = []

    def go(f: Path) -> None:
        try:
            store.create_project(uid, "Talk", f, ".mp4", info(120))
            results.append("ok")
        except NoMinutes:
            results.append("no")

    threads = [threading.Thread(target=go, args=(f,)) for f in files]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count("ok") == 7
    assert store.balance(uid) == 60
    assert len(store.projects(uid)) == 7


def test_delete_account_removes_everything(store, uid, tmp_path):
    pid = new_project(store, uid, tmp_path)
    folder = store.folder(pid)
    store.delete_account(uid)
    assert not folder.exists()
    with pytest.raises(StoreError):
        store.login("ana@example.com", PASSWORD)
    store.signup("ana@example.com", PASSWORD)  # the email can be used again


def test_maintenance_clears_old_files_but_keeps_clips(store, uid, tmp_path):
    t0 = clock.now()
    clock.set_fake(t0 - timedelta(days=store.settings.keep_days + 1))
    pid = new_project(store, uid, tmp_path)
    store.claim_project()
    store.finish_analysis(pid, [{"start": 1.0, "end": 30.0, "score": 0.9, "text": "hi"}], "local")
    clock.set_fake(t0)
    assert store.maintenance() == {"projects_cleared": 1}
    p = store.project(uid, pid)
    assert not p["has_source"] and len(p["clips"]) == 1
    with pytest.raises(StoreError):
        store.queue_render(uid, p["clips"][0]["id"])
