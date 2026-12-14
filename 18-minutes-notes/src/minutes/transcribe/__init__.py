"""Speech to text. Each transcriber turns one piece of audio into timed segments."""

from .base import Segment, TranscribeError, Transcriber

__all__ = ["Segment", "TranscribeError", "Transcriber"]
