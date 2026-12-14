"""An offline stand-in for trying the site without a speech model: it returns a fixed sample meeting, spread
over the length of the audio, and says plainly that it is a demo."""

from __future__ import annotations

from pathlib import Path

from .base import Segment, Transcriber

SAMPLE = [
    "This is a demo transcript, because no speech model is set up on this site.",
    "Install faster-whisper or add a Gemini key to transcribe real audio.",
    "Okay, let's start with the launch plan for the new booking page.",
    "We decided to launch on the first of February instead of the end of January.",
    "Aigerim will update the landing page copy by Friday.",
    "Dias, can you send the pricing table to the client by Wednesday?",
    "The open question is whether we need a Kazakh version from day one.",
    "Thanks everyone, that's all for today.",
]


class DemoTranscriber(Transcriber):
    name = "demo"

    def transcribe(self, path: Path, duration: float, language: str | None) -> tuple[list[Segment], str | None]:
        step = max(duration / len(SAMPLE), 0.5)
        return [Segment(i * step, (i + 1) * step, t) for i, t in enumerate(SAMPLE) if i * step < duration], "en"
