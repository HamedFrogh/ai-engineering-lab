"""Timed words and sentences: the shared language of transcription, highlight picking and captions.

A transcript is a list of words, each with a start and end in seconds. Whisper gives these directly. Captions a
person uploads (SRT or WebVTT, for example YouTube's own subtitles) give only lines with times, so the words of
each line are spread over its time by length. Sentences are found from punctuation and long pauses.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

SENTENCE_END = re.compile(r"[.!?…。؟]+[\"'»”)]*$")
PAUSE_BREAK = 1.2  # seconds of silence that end a sentence even without punctuation
MAX_SENTENCE_WORDS = 45


@dataclass
class Word:
    start: float
    end: float
    text: str

    def to_list(self) -> list:
        return [round(self.start, 3), round(self.end, 3), self.text]

    @classmethod
    def from_list(cls, row) -> Word:
        return cls(float(row[0]), float(row[1]), str(row[2]))


@dataclass
class Sentence:
    first: int  # index of the first word
    last: int  # index of the last word (inclusive)
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return self.end - self.start

    def as_dict(self) -> dict:
        return asdict(self)


class TranscriptError(Exception):
    """The transcript can't be used; the message is shown to the person."""


def clean(words: list[Word], duration: float | None = None) -> list[Word]:
    """Sorted, non-empty, non-overlapping words inside the video."""
    out: list[Word] = []
    for w in sorted(words, key=lambda w: (w.start, w.end)):
        text = " ".join(w.text.split())
        if not text:
            continue
        start, end = max(0.0, w.start), max(w.start, w.end)
        if duration is not None:
            if start >= duration:
                continue
            end = min(end, duration)
        if out and start < out[-1].end:
            start = out[-1].end
        if end <= start:
            end = start + 0.05
        out.append(Word(round(start, 3), round(end, 3), text))
    return out


def sentences(words: list[Word]) -> list[Sentence]:
    out: list[Sentence] = []
    first = 0
    for i, w in enumerate(words):
        last_word = i == len(words) - 1
        pause = (words[i + 1].start - w.end) if not last_word else 0.0
        long = i - first + 1 >= MAX_SENTENCE_WORDS
        if last_word or SENTENCE_END.search(w.text) or pause >= PAUSE_BREAK or long:
            chunk = words[first : i + 1]
            out.append(Sentence(first, i, chunk[0].start, chunk[-1].end, " ".join(x.text for x in chunk)))
            first = i + 1
    return out


def text_of(words: list[Word]) -> str:
    return " ".join(w.text for w in words)


def language_of(text: str) -> str:
    """A rough guess good enough to pick word lists: Russian/Kazakh (Cyrillic), Persian (Arabic script), English."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    cyr = sum("Ѐ" <= c <= "ӿ" for c in letters) / len(letters)
    arab = sum("؀" <= c <= "ۿ" for c in letters) / len(letters)
    if cyr > 0.4:
        kazakh = sum(c in "әғқңөұүһі" for c in text.lower())
        return "kk" if kazakh >= 3 else "ru"
    if arab > 0.4:
        return "fa"
    return "en"


# ---------------------------------------------------------------- uploaded captions

_TIME = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")
_TAG = re.compile(r"<[^>]+>|\{[^}]+\}")


def _seconds(match: re.Match) -> float:
    h, m, s, ms = match.groups()
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def parse_captions(text: str) -> list[Word]:
    """Read SRT or WebVTT. Each cue's words are spread over its time by their length."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿")
    blocks = re.split(r"\n\s*\n", text)
    words: list[Word] = []
    seen_lines: list[str] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        timing = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if timing is None:
            continue
        left, _, right = lines[timing].partition("-->")
        a, b = _TIME.search(left), _TIME.search(right)
        if not a or not b:
            continue
        start, end = _seconds(a), _seconds(b)
        body = " ".join(_TAG.sub("", ln) for ln in lines[timing + 1 :]).strip()
        if not body or end <= start:
            continue
        # YouTube's automatic captions repeat the previous line before the new one; drop the repeat
        if seen_lines and body.startswith(seen_lines[-1]) and len(body) > len(seen_lines[-1]):
            body = body[len(seen_lines[-1]) :].strip()
        elif seen_lines and body == seen_lines[-1]:
            continue
        seen_lines.append(_TAG.sub("", lines[-1]).strip())
        tokens = body.split()
        if not tokens:
            continue
        weights = [len(t) + 2 for t in tokens]
        total, t = sum(weights), start
        for tok, wgt in zip(tokens, weights, strict=True):
            span = (end - start) * wgt / total
            words.append(Word(t, t + span * 0.92, tok))
            t += span
    if not words:
        raise TranscriptError("No captions could be read from this file. Use an .srt or .vtt file.")
    return clean(words)


def to_srt(cues: list[tuple[float, float, str]]) -> str:
    def stamp(t: float) -> str:
        ms = round(max(0.0, t) * 1000)
        h, ms = divmod(ms, 3_600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    out = []
    for i, (start, end, text) in enumerate(cues, 1):
        out.append(f"{i}\n{stamp(start)} --> {stamp(end)}\n{text}\n")
    return "\n".join(out)
