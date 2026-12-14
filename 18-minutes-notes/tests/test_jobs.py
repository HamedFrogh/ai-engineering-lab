import httpx
import pytest
from conftest import needs_ffmpeg

from minutes import clock
from minutes.jobs import Crash, Pipeline, drain
from minutes.summarize.gemini import GeminiSummarizer
from minutes.transcribe.base import Segment, TranscribeError, Transcriber


class Counting(Transcriber):
    name = "fake"

    def __init__(self):
        self.calls = []

    def transcribe(self, path, duration, language):
        self.calls.append((path.name, round(duration)))
        return [Segment(0, 3, f"Aigerim will send part {path.name} by Friday.")], "en"


class Broken(Transcriber):
    name = "broken"

    def __init__(self, retryable):
        self.retryable = retryable

    def transcribe(self, path, duration, language):
        raise TranscribeError("service down", self.retryable)


@pytest.fixture
def ana(store):
    store.signup("ana@example.com", "correct horse battery")
    return store.session(store.login("ana@example.com", "correct horse battery")[0])[0]


def recorded(store, user, path, keep=False):
    nid = store.create_note(user, "record", consent=True, language="en", keep_audio=keep)
    store.append_chunk(user.id, nid, 0, path.read_bytes())
    store.finish_recording(user.id, nid)
    return nid


@needs_ffmpeg
def test_long_audio_is_cut_into_parts_with_the_right_times(store, ana, tone):
    store.settings.piece_minutes = 1
    t = Counting()
    nid = recorded(store, ana, tone(150))
    drain(Pipeline(store, t, use_default_summarizer=False))
    note = store.note(ana.id, nid)
    assert note["status"] == "done"
    assert [c[0] for c in t.calls] == ["piece0000.ogg", "piece0001.ogg", "piece0002.ogg"]
    assert [round(s["start"], 1) for s in note["segments"]] == [0, 60, 120]  # parts end on a packet edge
    assert not (store.folder(nid) / "pieces").exists() and not (store.folder(nid) / "source").exists()


@needs_ffmpeg
def test_a_dead_worker_is_replaced_after_the_lease(store, ana, tone):
    from datetime import timedelta

    store.settings.piece_minutes = 1
    nid = recorded(store, ana, tone(150))
    first = Pipeline(store, Counting(), use_default_summarizer=False)
    first.crash_at = "Transcribing part 2"
    with pytest.raises(Crash):
        first.run_once()
    second = Pipeline(store, Counting(), use_default_summarizer=False)
    assert second.run_once() is None  # still leased to the dead worker
    clock.set_fake(clock.now() + timedelta(seconds=store.settings.lease_seconds + 5))
    try:
        assert second.run_once() == nid
    finally:
        clock.set_fake(None)
    note = store.note(ana.id, nid)
    assert note["status"] == "done" and len(note["segments"]) == 3
    assert store.usage_summary(ana)["minutes_today"] == 3  # charged once, not twice


@needs_ffmpeg
def test_errors_retry_only_when_it_can_help(store, ana, tone):
    nid = recorded(store, ana, tone(5))
    drain(Pipeline(store, Broken(retryable=False), use_default_summarizer=False))
    note = store.note(ana.id, nid)
    assert note["status"] == "error" and "service down" in note["error"]

    nid2 = recorded(store, ana, tone(5))
    drain(Pipeline(store, Broken(retryable=True), use_default_summarizer=False))
    assert store.note(ana.id, nid2)["status"] == "queued"  # waits for its backoff, then tries again


@needs_ffmpeg
def test_gemini_summary_falls_back_to_local_when_it_fails(store, ana, tone):
    def handler(request):
        return httpx.Response(503)

    gemini = GeminiSummarizer(
        "k", "m", "https://gemini.test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    nid = recorded(store, ana, tone(8))
    drain(Pipeline(store, Counting(), gemini))
    s = store.note(ana.id, nid)["summary"]
    assert s["method"] == "local" and "503" in s["fallback_reason"]
    assert s["action_items"][0]["owner"] == "Aigerim"


@needs_ffmpeg
def test_retry_can_redo_only_the_summary(store, ana, tone):
    t = Counting()
    pipe = Pipeline(store, t, use_default_summarizer=False)
    nid = recorded(store, ana, tone(8))
    drain(pipe)
    store.retry(ana.id, nid, summary_only=True)
    drain(pipe)
    assert len(t.calls) == 1 and store.note(ana.id, nid)["status"] == "done"


@needs_ffmpeg
def test_whisper_gets_audio_decoded_by_ffmpeg(tone, monkeypatch):
    import numpy as np

    from minutes.transcribe import whisper

    seen = {}

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            seen["audio"] = audio
            part = type("Part", (), {"start": 0.0, "end": 2.0, "text": " Hello there. "})
            return iter([part]), type("Info", (), {"language": "en"})

    w = whisper.Whisper("tiny")
    monkeypatch.setattr(w, "_model", lambda: FakeModel())
    segs, lang = w.transcribe(tone(3), 3, None)
    assert isinstance(seen["audio"], np.ndarray) and seen["audio"].dtype == np.float32
    assert abs(len(seen["audio"]) / 16000 - 3) < 0.1
    assert [s.text for s in segs] == ["Hello there."] and lang == "en"
