"""The background jobs: finding clips, rendering, failures and refunds."""

from __future__ import annotations

import json
import shutil

import httpx
import pytest
from conftest import PASSWORD, needs_ffmpeg

from reelsmith import evaluation, media
from reelsmith.ai import Reranker
from reelsmith.jobs import Pipeline, drain
from reelsmith.store import Store

pytestmark = needs_ffmpeg


def upload(store: Store, uid: int, staged, with_captions: bool = True) -> str:
    video, srt = staged()
    return store.create_project(uid, "My talk", video, ".mp4", media.probe(video),
                                captions=srt if with_captions else None)  # fmt: skip


def test_captions_upload_becomes_clips_that_render(store, pipeline, uid, staged, talk_files):
    pid = upload(store, uid, staged)
    assert drain(pipeline) == 1
    p = store.project(uid, pid)
    assert p["status"] == "ready" and p["transcriber"] == "your captions" and p["ranker"] == "local"
    clips = p["clips"]
    assert 3 <= len(clips) <= 4
    hits = sum(evaluation._hit((c["start"], c["end"]), talk_files["gold"]) for c in clips[:3])
    assert hits >= 2  # the planted highlights are found from the captions
    for c in clips:
        assert c["status"] == "draft" and c["watermark"] and c["has_thumb"] and c["hook"]
        assert c["plan"]["layout"] == "fit"  # a test pattern has no face

    first = clips[0]["id"]
    store.update_clip(uid, first, {"style": "box", "hook": "Watch to the end", "edits": {"0": "Edited line"}})
    store.queue_render(uid, first)
    assert drain(pipeline) == 1
    clip = store.clip(uid, first)
    assert clip["status"] == "done" and clip["renders"] == 1
    out = store.clip_file(uid, first, "video")
    info = media.probe(out)
    assert (info.width, info.height) == (270, 480)
    assert abs(info.duration - (clip["end"] - clip["start"])) < 0.3
    assert "Edited line" in store.clip_file(uid, first, "srt").read_text()

    # rendering again replaces the old file
    store.update_clip(uid, first, {"style": "clean"})
    store.queue_render(uid, first)
    drain(pipeline)
    assert not out.exists() and store.clip_file(uid, first, "video").name.endswith("-2.mp4")


def test_trim_recomputes_the_framing_plan(store, pipeline, uid, staged):
    pid = upload(store, uid, staged)
    drain(pipeline)
    c = store.project(uid, pid)["clips"][0]
    store.update_clip(uid, c["id"], {"start": c["start"] + 2, "end": c["start"] + 12, "edits": {"0": "x"}})
    clip = store.clip(uid, c["id"])
    assert clip["edits"] == {}  # new times: caption lines are counted again
    store.queue_render(uid, c["id"])
    drain(pipeline)
    clip = store.clip(uid, c["id"])
    assert clip["plan"]["start"] == pytest.approx(c["start"] + 2)
    assert abs(media.probe(store.clip_file(uid, c["id"], "video")).duration - 10) < 0.3


def test_video_without_speech_fails_and_is_refunded(store, pipeline, uid, tmp_path):
    video = media.synth_video(tmp_path / "silent.mp4", 30, width=320, height=180, tone=False)
    pid = store.create_project(uid, "Silent", video, ".mp4", media.probe(video))
    assert store.balance(uid) == 14 * 60
    drain(pipeline)
    p = store.project(uid, pid)
    assert p["status"] == "error" and "sound" in p["error"]
    assert store.balance(uid) == 15 * 60


def test_bad_captions_fail_with_a_clear_message(store, pipeline, uid, staged):
    video, srt = staged()
    srt.write_text("this is not a caption file")
    pid = store.create_project(uid, "Talk", video, ".mp4", media.probe(video), captions=srt)
    drain(pipeline)
    p = store.project(uid, pid)
    assert p["status"] == "error" and "captions" in p["error"].lower()
    assert store.balance(uid) == 15 * 60


def test_demo_transcriber_reads_words_beside_the_video(store, pipeline, uid, staged, talk_files):
    video, _ = staged("plain")
    pid = store.create_project(uid, "Talk", video, ".mp4", media.probe(video))
    shutil.copy(talk_files["video"].with_name("talk.mp4.words.json"), store.folder(pid) / "source.mp4.words.json")
    drain(pipeline)
    p = store.project(uid, pid, with_words=True)
    assert p["status"] == "ready" and p["transcriber"] == "demo"
    assert len(p["words"]) == len(talk_files["words"])


def test_unexpected_crash_is_retried_then_refunded(store, uid, staged):
    class Broken(Pipeline):
        def analyze(self, job):
            raise RuntimeError("disk on fire")

    pid = upload(store, uid, staged)
    drain(Broken(store))
    p = store.project(uid, pid)
    assert p["status"] == "error" and "tried again" in p["error"]
    assert store.balance(uid) == 15 * 60
    store.retry(uid, pid)
    drain(Pipeline(store))
    assert store.project(uid, pid)["status"] == "ready"
    assert store.balance(uid) == 15 * 60 - 3 * 60


def test_ai_rerank_is_used_and_its_failure_falls_back(store, uid, staged):
    def answer(request: httpx.Request) -> httpx.Response:
        prompt = json.loads(request.content)["contents"][0]["parts"][0]["text"]
        n = prompt.count("\n[") + 1
        rows = [{"id": i, "score": 10 - i, "hook": f"Hook {i}", "title": f"Title {i}"} for i in range(n)]
        text = json.dumps({"clips": rows})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})

    client = httpx.Client(transport=httpx.MockTransport(answer))
    ok = Reranker("k", "gemini-test", "https://example.test", client=client)
    pid = upload(store, uid, staged)
    drain(Pipeline(store, reranker=ok))
    p = store.project(uid, pid)
    assert p["ranker"] == "gemini:gemini-test" and p["clips"][0]["hook"].startswith("Hook")

    down = Reranker("k", "m", "https://example.test",
                    client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503))))  # fmt: skip
    bo = store.signup("bo@example.com", PASSWORD)
    pid2 = upload(store, bo, staged)
    drain(Pipeline(store, reranker=down))
    p2 = store.project(bo, pid2)
    assert p2["status"] == "ready" and p2["ranker"] == "local" and 3 <= len(p2["clips"]) <= 4


def test_paid_account_renders_without_watermark(store, pipeline, uid, staged):
    admin = store.signup("admin@example.com", PASSWORD)
    pid = upload(store, uid, staged)
    drain(pipeline)
    oid = store.create_order(uid, "starter", "kaspi")
    store.claim_paid(uid, oid, "Ana")
    store.approve(admin, oid)
    clip = store.project(uid, pid)["clips"][0]
    assert not clip["watermark"]
    store.queue_render(uid, clip["id"])
    drain(pipeline)
    assert not store.clip(uid, clip["id"])["watermark"]


def test_render_limits(store, pipeline, uid, staged, settings):
    settings.queued_renders_per_user = 2
    pid = upload(store, uid, staged)
    drain(pipeline)
    ids = [c["id"] for c in store.project(uid, pid)["clips"]]
    store.queue_render(uid, ids[0])
    store.queue_render(uid, ids[0])  # asking twice is harmless
    store.queue_render(uid, ids[1])
    with pytest.raises(Exception, match="being made"):
        store.queue_render(uid, ids[2])
    with pytest.raises(Exception, match="being made"):
        store.update_clip(uid, ids[0], {"style": "pop"})
