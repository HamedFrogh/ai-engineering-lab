from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Segment:
    start: float
    end: float
    text: str


class TranscribeError(Exception):
    def __init__(self, message: str, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


class Transcriber:
    name = "base"

    def transcribe(self, path: Path, duration: float, language: str | None) -> tuple[list[Segment], str | None]:
        """Return the segments of one piece (times from the piece's start) and the detected language."""
        raise NotImplementedError


def clean(segments: list[Segment], duration: float) -> list[Segment]:
    """Keep segments in order, inside the audio, non-empty and non-overlapping."""
    out: list[Segment] = []
    for s in sorted(segments, key=lambda s: s.start):
        text = " ".join(s.text.split())
        if not text:
            continue
        start = max(0.0, min(s.start, duration))
        end = max(start, min(s.end if s.end > s.start else start + 1.0, duration + 1.0))
        if out and start < out[-1].end:
            start = out[-1].end
            end = max(end, start)
        out.append(Segment(round(start, 2), round(end, 2), text))
    return out
