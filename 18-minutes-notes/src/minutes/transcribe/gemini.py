"""Transcription with Gemini's free tier: audio goes in, JSON segments with times come out."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from pathlib import Path

import httpx

from .base import Segment, TranscribeError, Transcriber

PROMPT = (
    "Transcribe this audio word for word in the language it is spoken in. Do not translate, summarise or add "
    "anything that is not said. Leave out silence and background noise. Return JSON only, in this shape: "
    '{"language": "<ISO 639-1 code>", "segments": [{"start": <seconds>, "end": <seconds>, "text": "<words>"}]}. '
    "Make each segment one or two sentences, with times measured from the start of this audio."
)
RETRYABLE = {408, 429, 500, 502, 503, 504}


def parse_seconds(value) -> float:
    if isinstance(value, int | float):
        return float(value)
    text = str(value).strip()
    if ":" in text:  # "mm:ss" or "hh:mm:ss"
        total = 0.0
        for part in text.split(":"):
            total = total * 60 + float(part)
        return total
    return float(text)


def parse(body: dict, duration: float) -> tuple[list[Segment], str | None]:
    try:
        text = "".join(p.get("text", "") for p in body["candidates"][0]["content"]["parts"])
    except (KeyError, IndexError, TypeError) as e:
        reason = (body.get("promptFeedback") or {}).get("blockReason") or "no transcript in the answer"
        raise TranscribeError(f"Gemini returned {reason}", retryable=False) from e
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(text)
    except ValueError as e:
        raise TranscribeError("Gemini's transcript wasn't valid JSON") from e
    segments = []
    for row in data.get("segments") or []:
        try:
            start, end = parse_seconds(row["start"]), parse_seconds(row["end"])
        except (KeyError, ValueError, TypeError):
            continue
        if start > duration + 5:  # a time past the end of the audio: the model made it up
            continue
        segments.append(Segment(start, end, str(row.get("text") or "")))
    return segments, data.get("language")


class GeminiTranscriber(Transcriber):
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
        self.client = client or httpx.Client(timeout=httpx.Timeout(300.0, connect=15.0))
        self.name = f"gemini:{model}"

    def transcribe(self, path: Path, duration: float, language: str | None) -> tuple[list[Segment], str | None]:
        self.take_cap()
        prompt = PROMPT + (f" The audio is in the language with code {language}." if language else "")
        body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "inline_data": {
                                "mime_type": "audio/ogg",
                                "data": base64.b64encode(path.read_bytes()).decode(),
                            }
                        },
                        {"text": prompt},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
        }
        try:
            r = self.client.post(
                f"{self.base}/v1beta/models/{self.model}:generateContent",
                json=body,
                headers={"x-goog-api-key": self.api_key},
            )
        except httpx.HTTPError as e:
            raise TranscribeError(f"Gemini could not be reached: {e}") from e
        if r.status_code != 200:
            raise TranscribeError(f"Gemini answered {r.status_code}", retryable=r.status_code in RETRYABLE)
        return parse(r.json(), duration)
