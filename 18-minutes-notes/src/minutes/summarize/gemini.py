"""Summary with Gemini's free tier. Long transcripts are summarised in parts and then merged. Every item must
point at a moment in the transcript that actually says it; items that don't are dropped, so a made-up action
item never reaches the page."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx

from ..transcribe.base import Segment
from .text import clock, overlap

PART_WORDS = 7000  # a free-tier model handles this comfortably in one request

PROMPT = """You write notes from a transcript of a meeting, lecture or call. Use only what the transcript says.
Write in the language of the transcript. Each line of the transcript starts with its time in seconds in brackets.
Return JSON only, in this shape:
{"title": "<5 to 8 words>",
 "overview": "<2 or 3 sentences>",
 "key_points": [{"text": "...", "at": <seconds>}],
 "action_items": [{"task": "<what to do>", "owner": "<name as said, or null>",
                   "due": "<deadline as said, or null>", "at": <seconds>}],
 "decisions": [{"text": "...", "at": <seconds>}],
 "questions": [{"text": "<question left open>", "at": <seconds>}]}
"at" is the time of the line where it is said. Only list an action item if someone is asked to do something or
says they will. Use null for an owner or deadline that is not said. Leave a list empty if there is nothing for it.
"""


class SummaryError(Exception):
    pass


def transcript_lines(segments: list[Segment]) -> list[str]:
    return [f"[{s.start:.0f}] {s.text}" for s in segments]


def parts(segments: list[Segment]) -> list[list[Segment]]:
    out, current, count = [], [], 0
    for s in segments:
        n = len(s.text.split())
        if current and count + n > PART_WORDS:
            out.append(current)
            current, count = [], 0
        current.append(s)
        count += n
    if current:
        out.append(current)
    return out


def grounded(text: str, at, segments: list[Segment], window: float = 45.0) -> float | None:
    """Return the start time of the segment that backs this item, or None if nothing near `at` says it."""
    try:
        at = float(at)
    except (TypeError, ValueError):
        return None
    best, best_key = None, (0.0, 0.0, 0.0)
    for i, s in enumerate(segments):
        if abs(s.start - at) > window:
            continue
        # an item may span a line break, so neighbours count; ties go to the line that says it, then the nearest
        context = " ".join(x.text for x in segments[max(0, i - 1) : i + 2])
        key = (overlap(text, context), overlap(text, s.text), -abs(s.start - at))
        if key > best_key:
            best, best_key = s.start, key
    return best if best_key[0] >= 0.5 else None


def check(raw: dict, segments: list[Segment]) -> tuple[dict, int]:
    """Keep only items backed by the transcript; return the cleaned summary and how many were dropped."""
    dropped = 0
    out = {"title": str(raw.get("title") or "")[:120], "overview": str(raw.get("overview") or "")[:1200]}
    for key, field in (("key_points", "text"), ("decisions", "text"), ("questions", "text"), ("action_items", "task")):
        items = []
        for item in raw.get(key) or []:
            if not isinstance(item, dict) or not str(item.get(field) or "").strip():
                continue
            text = str(item[field]).strip()[:300]
            backing = text + " " + str(item.get("owner") or "") + " " + str(item.get("due") or "")
            at = grounded(backing if key == "action_items" else text, item.get("at"), segments)
            if at is None:
                dropped += 1
                continue
            row = {field: text, "at": at}
            if key == "action_items":
                row["owner"] = (str(item.get("owner")).strip() or None) if item.get("owner") else None
                row["due"] = (str(item.get("due")).strip().lower() or None) if item.get("due") else None
            items.append(row)
        out[key] = items[:15]
    return out, dropped


class GeminiSummarizer:
    def __init__(
        self,
        api_key: str,
        model: str,
        base: str,
        take_cap: Callable[[], None] | None = None,
        client: httpx.Client | None = None,
    ):
        self.api_key = api_key
        self.model = model
        self.base = base.rstrip("/")
        self.take_cap = take_cap or (lambda: None)
        self.client = client or httpx.Client(timeout=httpx.Timeout(180.0, connect=15.0))
        self.name = f"gemini:{model}"

    def _ask(self, text: str) -> dict:
        self.take_cap()
        body = {
            "contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
        }
        try:
            r = self.client.post(
                f"{self.base}/v1beta/models/{self.model}:generateContent",
                json=body,
                headers={"x-goog-api-key": self.api_key},
            )
        except httpx.HTTPError as e:
            raise SummaryError(f"Gemini could not be reached: {e}") from e
        if r.status_code != 200:
            raise SummaryError(f"Gemini answered {r.status_code}")
        try:
            answer = "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"])
            answer = answer.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            data = json.loads(answer)
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise SummaryError("Gemini's summary wasn't valid JSON") from e
        if not isinstance(data, dict):
            raise SummaryError("Gemini's summary wasn't a JSON object")
        return data

    def summarize(self, segments: list[Segment], duration: float) -> dict:
        chunks = parts(segments)
        if len(chunks) == 1:
            raw = self._ask(PROMPT + "\nTranscript:\n" + "\n".join(transcript_lines(segments)))
        else:
            partials = [
                self._ask(
                    PROMPT + f"\nThis is part {i + 1} of {len(chunks)}.\nTranscript:\n" + "\n".join(transcript_lines(c))
                )
                for i, c in enumerate(chunks)
            ]
            raw = {
                k: [x for p in partials for x in (p.get(k) or [])]
                for k in ("key_points", "action_items", "decisions", "questions")
            }
            overviews = "\n".join(
                f"Part {i + 1} ({clock(c[0].start)}): {p.get('overview', '')}"
                for i, (p, c) in enumerate(zip(partials, chunks, strict=True))
            )
            merged = self._ask(
                "These are overviews of consecutive parts of one recording. Return JSON only: "
                '{"title": "<5 to 8 words>", "overview": "<3 or 4 sentences for the whole recording>"}. '
                "Write in the same language.\n" + overviews
            )
            raw["title"], raw["overview"] = merged.get("title"), merged.get("overview")
        summary, dropped = check(raw, segments)
        summary["method"] = self.name
        summary["dropped_unsupported"] = dropped
        return summary
