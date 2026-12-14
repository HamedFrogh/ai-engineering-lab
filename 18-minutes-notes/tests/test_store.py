from datetime import timedelta

import pytest

from minutes import clock, quota
from minutes.store import NotFound, OutOfOrder, StoreError
from minutes.transcribe.base import Segment


@pytest.fixture
def ana(store):
    store.signup("ana@example.com", "correct horse battery")
    return store.session(store.login("ana@example.com", "correct horse battery")[0])[0]


@pytest.fixture
def ben(store):
    store.signup("ben@example.com", "correct horse battery")
    return store.session(store.login("ben@example.com", "correct horse battery")[0])[0]


def test_no_recording_without_consent(store, ana):
    with pytest.raises(StoreError):
        store.create_note(ana, "record", consent=False, language="en")


def test_chunks_are_idempotent_and_in_order(store, ana):
    nid = store.create_note(ana, "record", consent=True, language="en")
    assert store.append_chunk(ana.id, nid, 0, b"aaa") == 1
    assert store.append_chunk(ana.id, nid, 0, b"aaa") == 1  # sent again: ignored
    with pytest.raises(OutOfOrder) as e:
        store.append_chunk(ana.id, nid, 2, b"ccc")
    assert e.value.expected == 1
    assert store.append_chunk(ana.id, nid, 1, b"bbb") == 2
    assert (store.folder(nid) / "source").read_bytes() == b"aaabbb"


def test_people_only_see_their_own_notes(store, ana, ben):
    nid = store.create_note(ana, "record", consent=True, language="en")
    for call in (
        lambda: store.note(ben.id, nid),
        lambda: store.append_chunk(ben.id, nid, 0, b"x"),
        lambda: store.rename(ben.id, nid, "mine now"),
        lambda: store.delete_note(ben.id, nid),
    ):
        with pytest.raises(NotFound):
            call()
    assert store.notes(ben.id) == []
    assert [n["id"] for n in store.notes(ana.id)] == [nid]


def test_note_ids_cannot_reach_outside_the_data_folder(store):
    with pytest.raises(NotFound):
        store.folder("../../etc")


def test_empty_recording_is_dropped_on_finish(store, ana):
    nid = store.create_note(ana, "record", consent=True, language="en")
    with pytest.raises(StoreError):
        store.finish_recording(ana.id, nid)
    assert store.notes(ana.id) == []
    assert not store.folder(nid).exists()


def test_daily_note_limit(store, ana):
    store.settings.limits.notes_per_day = 2
    for _ in range(2):
        store.create_note(ana, "record", consent=True, language="en")
    with pytest.raises(quota.OverLimit):
        store.create_note(ana, "record", consent=True, language="en")


def test_search_finds_words_in_the_transcript(store, ana):
    nid = store.create_note(ana, "record", consent=True, language="en", title="Monday standup")
    store.save_transcript(nid, [Segment(0, 4, "The invoice for Kaspi is late.")], "en", "demo")
    hits = store.notes(ana.id, q="kaspi")
    assert [h["id"] for h in hits] == [nid] and "Kaspi" in hits[0]["match"]["text"]
    assert store.notes(ana.id, q="nothing like this") == []


def test_claim_respects_the_lease(store, ana):
    nid = store.create_note(ana, "record", consent=True, language="en")
    store.append_chunk(ana.id, nid, 0, b"x")
    store.finish_recording(ana.id, nid)
    start = clock.now()
    clock.set_fake(start)
    try:
        assert store.claim()["id"] == nid
        assert store.claim() is None  # someone has it
        clock.set_fake(start + timedelta(seconds=store.settings.lease_seconds + 1))
        again = store.claim()
        assert again["id"] == nid and again["attempt"] == 2
    finally:
        clock.set_fake(None)


def test_minutes_are_charged_once(store, ana):
    nid = store.create_note(ana, "record", consent=True, language="en")
    store.set_audio(nid, "audio.ogg", 125)
    store.set_audio(nid, "audio.ogg", 125)
    assert store.usage_summary(ana)["minutes_today"] == 3


def test_deleting_the_account_removes_files(store, ana):
    nid = store.create_note(ana, "record", consent=True, language="en")
    store.append_chunk(ana.id, nid, 0, b"x")
    store.delete_account(ana.id)
    assert not store.folder(nid).exists()


def test_a_half_written_piece_is_overwritten_on_resend(store, ana):
    nid = store.create_note(ana, "record", consent=True, language="en")
    store.append_chunk(ana.id, nid, 0, b"aaa")
    with open(store.folder(nid) / "source", "ab") as f:  # bytes written, but the database never heard of them
        f.write(b"bb")
    store.append_chunk(ana.id, nid, 1, b"bbb")
    assert (store.folder(nid) / "source").read_bytes() == b"aaabbb"
