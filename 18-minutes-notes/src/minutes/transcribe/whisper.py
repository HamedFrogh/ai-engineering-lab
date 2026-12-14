"""Local transcription with faster-whisper: free, private, no account. Runs on CPU."""

from __future__ import annotations

import threading
from pathlib import Path

from .. import audio
from .base import Segment, TranscribeError, Transcriber

_models: dict[tuple[str, str], object] = {}
_lock = threading.Lock()


def installed() -> bool:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return True


class Whisper(Transcriber):
    def __init__(self, model: str = "base", compute: str = "int8"):
        self.model_name = model
        self.compute = compute
        self.name = f"whisper:{model}"

    def _model(self):
        key = (self.model_name, self.compute)
        with _lock:
            if key not in _models:
                from faster_whisper import WhisperModel

                _models[key] = WhisperModel(self.model_name, device="cpu", compute_type=self.compute)
            return _models[key]

    def transcribe(self, path: Path, duration: float, language: str | None) -> tuple[list[Segment], str | None]:
        try:
            # decoded with ffmpeg here, not by faster-whisper's own PyAV decoder, which breaks with some PyAV versions
            parts, info = self._model().transcribe(
                audio.samples(path),
                language=language or None,
                beam_size=1,
                vad_filter=True,  # skips silence, which also stops whisper inventing text in quiet parts
                condition_on_previous_text=False,
            )
            segments = [Segment(p.start, p.end, p.text.strip()) for p in parts]
        except (RuntimeError, OSError, ValueError, audio.AudioError) as e:
            raise TranscribeError(f"local transcription failed: {e}") from e
        return segments, getattr(info, "language", None)
