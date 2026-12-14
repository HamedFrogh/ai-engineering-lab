import json

import httpx
import pytest

from minutes import export
from minutes.summarize.gemini import GeminiSummarizer, check
from minutes.transcribe.base import Segment, TranscribeError
from minutes.transcribe.gemini import GeminiTranscriber, parse

SEGS = [
    Segment(0, 4, "Let's talk about the launch."),
    Segment(5, 9, "Aigerim will send the pricing table by Friday."),
    Segment(10, 14, "We decided to launch in February."),
]


def note(lang="en", segments=SEGS):
    return {
        "id": "a" * 24,
        "title": "Launch plan" if lang == "en" else "План запуска",
        "status": "done",
        "created_at": "2026-12-14 10:00:00",
        "duration": 15.0,
        "language": lang,
        "summary": {
            "title": "Launch plan",
            "overview": "A short meeting.",
            "key_points": [{"text": "Launch is in February.", "at": 10}],
            "action_items": [{"task": "send the pricing table", "owner": "Aigerim", "due": "friday", "at": 5}],
            "decisions": [{"text": "Launch in February.", "at": 10}],
            "questions": [],
            "method": "local",
        },
        "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in segments],
    }


def test_every_format_renders():
    n = note()
    md = export.render(n, "md").decode()
    assert "Aigerim" in md and "send the pricing table" in md and "[0:05]" in md
    srt = export.render(n, "srt").decode()
    assert srt.startswith("1\n00:00:00,000 --> 00:00:04,000\n")
    assert export.render(n, "vtt").decode().startswith("WEBVTT")
    assert export.render(n, "pdf").startswith(b"%PDF")
    assert "pricing" in export.render(n, "txt").decode()


def test_russian_pdf_keeps_cyrillic():
    n = note("ru", [Segment(0, 4, "Айгерим отправит таблицу до пятницы.")])
    assert export.render(n, "pdf").startswith(b"%PDF")
    assert "План запуска" in export.render(n, "md").decode()


def gemini_answer(payload) -> httpx.MockTransport:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return httpx.MockTransport(
        lambda req: httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})
    )


def test_made_up_action_items_are_dropped():
    raw = {
        "action_items": [
            {"task": "send the pricing table", "owner": "Aigerim", "due": "Friday", "at": 6},
            {"task": "hire three new engineers", "owner": "Dias", "due": None, "at": 6},
        ],
        "decisions": [{"text": "We decided to launch in February", "at": 300}],  # wrong time
    }
    out, dropped = check(raw, SEGS)
    assert [a["owner"] for a in out["action_items"]] == ["Aigerim"]
    assert out["action_items"][0]["at"] == 5 and out["decisions"] == [] and dropped == 2


def test_gemini_summarizer_end_to_end():
    answer = {
        "title": "Launch",
        "overview": "x",
        "action_items": [{"task": "send the pricing table", "owner": "Aigerim", "due": "Friday", "at": 5}],
    }
    s = GeminiSummarizer("k", "gemini-x", "https://g.test", client=httpx.Client(transport=gemini_answer(answer)))
    out = s.summarize(SEGS, 15)
    assert out["method"] == "gemini:gemini-x" and out["action_items"][0]["due"] == "friday"


def test_gemini_transcript_parsing(tmp_path):
    body = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": "```json\n"
                            + json.dumps(
                                {
                                    "language": "ru",
                                    "segments": [
                                        {"start": "0:01", "end": "0:04", "text": "Привет"},
                                        {"start": 999, "end": 1000, "text": "made up"},
                                    ],
                                }
                            )
                            + "\n```"
                        }
                    ]
                }
            }
        ]
    }
    segs, lang = parse(body, 30)
    assert lang == "ru" and [(s.start, s.text) for s in segs] == [(1.0, "Привет")]
    with pytest.raises(TranscribeError) as e:
        parse({"promptFeedback": {"blockReason": "SAFETY"}}, 30)
    assert not e.value.retryable

    f = tmp_path / "a.ogg"
    f.write_bytes(b"OggS")
    busy = GeminiTranscriber(
        "k", "m", "https://g.test", client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(429)))
    )
    with pytest.raises(TranscribeError) as e:
        busy.transcribe(f, 3, None)
    assert e.value.retryable
