"""Transcripts, captions and clip picking (pure Python)."""

from __future__ import annotations

import itertools
import json
import random

import httpx
import pytest

from reelsmith import evaluation, highlights
from reelsmith.ai import AIError, Reranker
from reelsmith.captions import STYLES, apply_edits, ass, chunks, srt_cues
from reelsmith.transcript import TranscriptError, Word, clean, language_of, parse_captions, sentences, to_srt

SRT = """1
00:00:01,000 --> 00:00:03,000
Hello <i>there</i>, friends.

2
00:00:03,500 --> 00:00:06,000
Today we talk about sleep.
"""

VTT = """WEBVTT

00:01.000 --> 00:03.000
Hello there

00:03.000 --> 00:05.000
Hello there
and welcome
"""


def test_parse_srt_strips_tags_and_spreads_words():
    words = parse_captions(SRT)
    assert [w.text for w in words] == ["Hello", "there,", "friends.", "Today", "we", "talk", "about", "sleep."]
    assert words[0].start == 1.0 and words[2].end <= 3.0 and words[3].start >= 3.5
    assert all(a.end <= b.start for a, b in itertools.pairwise(words))


def test_parse_vtt_drops_youtube_repeats():
    assert [w.text for w in parse_captions(VTT)] == ["Hello", "there", "and", "welcome"]


def test_unreadable_captions_are_refused():
    with pytest.raises(TranscriptError):
        parse_captions("just some text with no times")


def test_srt_round_trip():
    text = to_srt([(0.0, 1.5, "a b"), (3661.25, 3662.0, "c")])
    assert "01:01:01,250 --> 01:01:02,000" in text
    assert [w.text for w in parse_captions(text)] == ["a", "b", "c"]


def test_clean_sorts_trims_and_fixes_overlaps():
    words = clean([Word(5, 6, "late"), Word(1, 2, " a "), Word(1.5, 1.6, "b"), Word(2, 2, ""), Word(9, 12, "x")], 10)
    assert [w.text for w in words] == ["a", "b", "late", "x"]
    assert words[1].start >= words[0].end and words[-1].end == 10


def test_sentences_split_on_punctuation_and_pauses():
    ws = [Word(0, 0.3, "One."), Word(0.4, 0.6, "two"), Word(2.5, 2.8, "three")]
    assert [s.text for s in sentences(ws)] == ["One.", "two", "three"]


def test_language_guess():
    assert language_of("Hello and welcome") == "en"
    assert language_of("Привет и добро пожаловать") == "ru"
    assert language_of("Сәлеметсіз бе, қалайсыз, бүгін әңгімелесейік") == "kk"
    assert language_of("سلام دوستان عزیز") == "fa"


def test_caption_chunks_and_edits():
    ws = [Word(i * 0.4, i * 0.4 + 0.3, t) for i, t in enumerate("this is the one habit that changed my sleep.".split())]
    chs = chunks(ws, 0.0, 10.0)
    assert " ".join(c.text for c in chs) == "this is the one habit that changed my sleep."
    assert all(len(c.text) <= 32 for c in chs)
    edited = apply_edits(chs, {"0": "THIS is", "99": "ignored"})
    assert edited[0].text.startswith("THIS")
    cues = srt_cues(edited, 1.0, 5.0)
    assert cues[0][0] >= 0 and cues[-1][1] <= 4.0 + 1e-6


def test_ass_has_style_hook_and_watermark():
    ws = [Word(10 + i * 0.4, 10.3 + i * 0.4, t) for i, t in enumerate("sleep is a skill you can train".split())]
    for name in STYLES:
        text = ass(chunks(ws, 10, 14), 10, 14, 270, 480, style=name, hook="Sleep is a skill", watermark="Made with")
        assert "PlayResX: 270" in text and "sleep is a skill" in text.lower() and "Made with" in text
        assert "Dialogue:" in text
    plain = ass(chunks(ws, 10, 14), 10, 14, 270, 480)
    assert "Made with" not in plain


def test_ass_escapes_braces_in_edited_text():
    ws = [Word(0, 0.5, "{\\pos(1,1)}hi")]
    text = ass(chunks(ws, 0, 1), 0, 1, 270, 480)
    assert "{\\pos(1,1)}hi" not in text


def test_how_many_clips():
    assert highlights.how_many(60) == 3
    assert highlights.how_many(30 * 60) == 12
    assert highlights.how_many(15 * 60) == 6


def test_picker_finds_the_planted_highlights():
    talk = evaluation.build_talk(random.Random(5), "en", segments=12, highlights=4)
    picked = highlights.pick(talk.words, 4, language="en")
    assert len(picked) == 4
    hits = sum(evaluation._hit((c.start, c.end), talk.gold) for c in picked)
    assert hits >= 3
    for c in picked:
        assert 15 <= c.duration <= 60 and c.hook and c.title and c.hashtags and c.reasons
    for a in picked:
        for b in picked:
            assert a is b or highlights.overlap(a, b) <= 0


def test_picker_on_tiny_input():
    assert highlights.pick([]) == []
    assert highlights.pick([Word(0, 1, "hi")], 3) == []


def test_benchmark_gates_hold_on_a_small_run():
    result = evaluation.run(talks=30, seed=3)
    assert evaluation.failures(result) == []
    assert "All gates pass" in evaluation.markdown(result)


def _gemini(answer, status=200):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["key"] == "k"
        body = {"candidates": [{"content": {"parts": [{"text": json.dumps(answer)}]}}]}
        return httpx.Response(status, json=body)

    return Reranker("k", "m", "https://example.test", client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_reranker_blends_scores_and_takes_titles():
    talk = evaluation.build_talk(random.Random(9), "en", segments=10, highlights=3)
    cands = highlights.pick(talk.words, 3, language="en", pool=6)
    second, first = cands[1], cands[0]
    rr = _gemini({"clips": [{"id": 1, "score": 10, "hook": "Watch this", "title": "The best part"},
                            {"id": 0, "score": 1}, {"id": "junk"}, {"id": 99, "score": 5}]})  # fmt: skip
    out = rr.rerank(cands, 3)
    assert len(out) == 3 and out[0] is second
    assert second.hook == "Watch this" and second.title == "The best part"
    assert any("AI rated it 10/10" in r for r in second.reasons)
    assert first not in out[:1]


def test_reranker_errors_are_reported_not_raised_blindly():
    talk = evaluation.build_talk(random.Random(9), "en", segments=10, highlights=3)
    cands = highlights.pick(talk.words, 3, language="en", pool=6)
    with pytest.raises(AIError):
        _gemini({"nothing": 1}).rerank(cands, 3)
    with pytest.raises(AIError):
        _gemini({}, status=429).rerank(cands, 3)


def test_a_clip_does_not_run_on_into_a_second_topic():
    """Two strong moments back to back: the picker cuts them apart instead of making one clip of both."""
    lines = [
        "Most people price their coaching completely wrong.",
        "My first business sold training plans, and I priced them below cost for almost a year.",
        "Charge for the result you deliver, not the hours you spend, and say the price out loud.",
        "That's why the price tells people how seriously to take you.",
        "Have you ever wondered why your videos get no views?",
        "Our team cut meetings from five a week to one, and shipped the app two months early.",
        "Record yourself once, watch it at double speed, and fix only the biggest problem.",
        "The key is to make the habit so small you can't say no to it.",
    ]
    words, t = [], 0.0
    for line in lines:
        for tok in line.split():
            words.append(Word(round(t, 2), round(t + 0.2, 2), tok))
            t += 0.3
        t += 0.4
    split = words[sum(len(x.split()) for x in lines[:4])].start
    clips = highlights.pick(words, 2, language="en")
    assert len(clips) == 2
    assert all(c.end <= split + 0.01 or c.start >= split - 0.01 for c in clips), [(c.start, c.end) for c in clips]
