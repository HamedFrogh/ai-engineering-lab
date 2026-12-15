"""Speech to timed words. Local faster-whisper (free, private, runs on a CPU) gives word timestamps directly.
The demo transcriber reads a sidecar file or makes up a talk, so tests and the load test run without a model."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from . import media
from .transcript import Word, clean


class SpeechError(Exception):
    def __init__(self, message: str, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


class Transcriber:
    name = "base"

    def words(self, audio: Path, duration: float, language: str | None) -> tuple[list[Word], str | None]:
        raise NotImplementedError


_models: dict[tuple[str, str], object] = {}
_lock = threading.Lock()


def whisper_installed() -> bool:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return True


class Whisper(Transcriber):
    def __init__(self, model: str = "base", compute: str = "int8"):
        self.model_name, self.compute = model, compute
        self.name = f"whisper:{model}"

    def _model(self):
        key = (self.model_name, self.compute)
        with _lock:
            if key not in _models:
                from faster_whisper import WhisperModel

                _models[key] = WhisperModel(self.model_name, device="cpu", compute_type=self.compute)
            return _models[key]

    def words(self, audio: Path, duration: float, language: str | None) -> tuple[list[Word], str | None]:
        try:
            parts, info = self._model().transcribe(
                media.samples(audio),
                language=language or None,
                beam_size=1,
                word_timestamps=True,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            out = [Word(w.start, w.end, w.word.strip()) for seg in parts for w in (seg.words or [])]
        except (RuntimeError, OSError, ValueError, media.MediaError) as e:
            raise SpeechError(f"speech recognition failed: {e}") from e
        return clean(out, duration), getattr(info, "language", None)


DEMO_TALK = [
    "Why do most people quit the gym after three weeks?",
    "It's not because they're lazy.",
    "The real reason is that they start with a plan built for someone else.",
    "When I started training I copied a program from a bodybuilder and I was sore for a week.",
    "So here's the thing: the best program is the one you will actually do.",
    "Okay, um, so, yeah, let me check the chat for a second.",
    "Thanks for all the comments, by the way.",
    "Stop chasing the perfect plan and start with two short sessions a week.",
    "That's why I tell every client the same rule: show up first, optimise later.",
    "And, uh, I think, you know, that was kind of the thing.",
    "Here are three mistakes I see every single day.",
    "Number one: no warm up.",
    "Number two: no sleep.",
    "Number three: comparing yourself to people on the internet.",
    "Remember, the lesson is simple: consistency beats intensity.",
]


class Demo(Transcriber):
    """Reads `<audio>.words.json` when present (a list of [start, end, text]); otherwise repeats a sample talk."""

    name = "demo"

    def __init__(self, words_per_second: float = 2.6):
        self.wps = words_per_second

    def words(self, audio: Path, duration: float, language: str | None) -> tuple[list[Word], str | None]:
        side = audio.with_name(audio.name + ".words.json")
        if side.exists():
            return clean([Word.from_list(r) for r in json.loads(side.read_text())], duration), "en"
        out, t, k = [], 0.4, 0
        while t < duration - 0.5:
            sentence = DEMO_TALK[k % len(DEMO_TALK)].split()
            for tok in sentence:
                d = 0.12 + 0.045 * len(tok)
                if t + d > duration:
                    break
                out.append(Word(t, t + d, tok))
                t += 1 / self.wps
            t += 0.5
            k += 1
        return clean(out, duration), "en"


def make(settings) -> Transcriber:
    choice = settings.transcriber
    if choice == "auto":
        if whisper_installed():
            choice = "whisper"
        elif settings.dev:
            choice = "demo"
        else:
            raise RuntimeError(
                "No speech recognition is set up. Install the whisper extra (pip install '.[whisper]'), "
                "or set REELSMITH_DEV=1 to try the site with a demo transcriber."
            )
    if choice == "whisper":
        if not whisper_installed():
            raise RuntimeError("REELSMITH_TRANSCRIBER=whisper but faster-whisper isn't installed.")
        return Whisper(settings.whisper_model, settings.whisper_compute)
    if choice == "demo":
        return Demo()
    raise RuntimeError(f"Unknown REELSMITH_TRANSCRIBER: {choice}")


def save_words(path: Path, words: list[Word]) -> None:
    path.write_text(json.dumps([w.to_list() for w in words], ensure_ascii=False))


def load_words(text: str | None) -> list[Word]:
    return [Word.from_list(r) for r in json.loads(text)] if text else []
