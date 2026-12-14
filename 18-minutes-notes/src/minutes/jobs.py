"""The background work: convert the audio, cut it into pieces, transcribe each piece, save the transcript in one
go, summarise it, and delete the audio. A job that dies half way is picked up again when its lease runs out, and
because each step either starts over or is skipped when already done, a retry never doubles anything."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from . import audio, quota
from .config import Settings
from .store import NotFound, Store
from .summarize import local
from .summarize.gemini import GeminiSummarizer, SummaryError
from .transcribe import whisper
from .transcribe.base import Segment, TranscribeError, Transcriber, clean
from .transcribe.demo import DemoTranscriber
from .transcribe.gemini import GeminiTranscriber

log = logging.getLogger("minutes.jobs")


class Crash(BaseException):
    """Raised only by tests, to stop a job dead as if the server had lost power."""


def make_transcriber(settings: Settings, store: Store) -> Transcriber:
    choice = settings.transcriber
    if choice == "auto":
        if whisper.installed():
            choice = "whisper"
        elif settings.gemini_api_key:
            choice = "gemini"
        elif settings.dev:
            choice = "demo"
        else:
            raise RuntimeError(
                "No speech-to-text is set up. Install the whisper extra (pip install '.[whisper]') "
                "or set GEMINI_API_KEY. For trying the site without either, set MINUTES_DEV=1."
            )
    if choice == "whisper":
        if not whisper.installed():
            raise RuntimeError("MINUTES_TRANSCRIBER=whisper but faster-whisper isn't installed.")
        return whisper.Whisper(settings.whisper_model, settings.whisper_compute)
    if choice == "gemini":
        if not settings.gemini_api_key:
            raise RuntimeError("MINUTES_TRANSCRIBER=gemini needs GEMINI_API_KEY.")
        return GeminiTranscriber(
            settings.gemini_api_key,
            settings.gemini_model,
            settings.gemini_base,
            take_cap=lambda: store.take_provider("gemini"),
        )
    if choice == "demo":
        return DemoTranscriber()
    raise RuntimeError(f"Unknown MINUTES_TRANSCRIBER: {choice}")


def make_summarizer(settings: Settings, store: Store) -> GeminiSummarizer | None:
    choice = settings.summarizer
    if choice == "auto":
        choice = "gemini" if settings.gemini_api_key else "local"
    if choice == "gemini":
        if not settings.gemini_api_key:
            raise RuntimeError("MINUTES_SUMMARIZER=gemini needs GEMINI_API_KEY.")
        return GeminiSummarizer(
            settings.gemini_api_key,
            settings.gemini_model,
            settings.gemini_base,
            take_cap=lambda: store.take_provider("gemini"),
        )
    if choice == "local":
        return None
    raise RuntimeError(f"Unknown MINUTES_SUMMARIZER: {choice}")


class Pipeline:
    def __init__(
        self,
        store: Store,
        transcriber: Transcriber | None = None,
        summarizer: GeminiSummarizer | None = None,
        use_default_summarizer: bool = True,
    ):
        self.store = store
        self.settings = store.settings
        self.transcriber = transcriber or make_transcriber(self.settings, store)
        if summarizer is None and use_default_summarizer:
            summarizer = make_summarizer(self.settings, store)
        self.summarizer = summarizer
        self.crash_at: str | None = None  # tests: stage name at which to stop dead

    def _stage(self, note_id: str, stage: str, progress: float) -> None:
        if self.crash_at and stage.startswith(self.crash_at):
            raise Crash(stage)
        self.store.heartbeat(note_id, stage, progress)

    def run_once(self) -> str | None:
        job = self.store.claim()
        if not job:
            return None
        self.process(job)
        return job["id"]

    def process(self, job: dict) -> None:
        nid = job["id"]
        try:
            truncated = False
            if job["has_transcript"] and job["duration"]:
                segs, duration = self.store.transcript(nid), job["duration"]
            else:
                segs, duration, truncated = self._transcribe(job)
            self._stage(nid, "Writing the summary", 0.9)
            summary = self._summarize(segs, duration)
            if truncated:
                summary["truncated_at_minutes"] = self.settings.limits.max_minutes_per_note
            self._stage(nid, "Saving", 0.98)
            self.store.finish(nid, summary, summary.get("method", "local"), summary.get("title"))
        except NotFound:
            log.info("note %s was deleted while it was being processed", nid)
        except TranscribeError as e:
            self.store.fail(nid, f"Transcription failed: {e}", e.retryable)
        except audio.AudioError as e:
            self.store.fail(nid, f"This audio couldn't be read: {e}", retry=False)
        except quota.OverLimit as e:
            if e.what == "minutes":
                self.store.fail(nid, "You've used today's transcription minutes. Try again tomorrow.", retry=False)
            else:
                self.store.fail(nid, "The free AI service is busy. Trying again shortly.", retry=True)
        except Crash:
            raise
        except Exception as e:  # anything unexpected: log it, keep the worker alive, retry the job
            log.exception("note %s failed", nid)
            self.store.fail(nid, f"Something went wrong ({type(e).__name__}). Trying again.", retry=True)

    def _transcribe(self, job: dict) -> tuple[list[Segment], float, bool]:
        nid = job["id"]
        folder = self.store.folder(nid)
        src, converted = folder / "source", folder / "audio.ogg"
        limit = self.settings.limits.max_minutes_per_note * 60
        self._stage(nid, "Preparing the audio", 0.02)
        if src.exists():
            duration = audio.normalize(src, converted, limit)
        elif converted.exists() and job["duration"]:
            duration = job["duration"]
        else:
            raise audio.AudioError("the audio file is missing")
        self.store.set_audio(nid, "audio.ogg", duration)
        truncated = duration >= limit - 1  # ffmpeg stopped at the per-note limit

        piece = self.settings.piece_minutes * 60
        pieces = audio.split(converted, folder / "pieces", piece) if duration > piece * 1.2 else [(0.0, converted)]
        language = job["language"] if job["language"] not in (None, "auto") else None
        found: list[Segment] = []
        detected: str | None = None
        for i, (start, path) in enumerate(pieces):
            self._stage(nid, f"Transcribing part {i + 1} of {len(pieces)}", 0.05 + 0.8 * i / len(pieces))
            end = pieces[i + 1][0] if i + 1 < len(pieces) else duration
            segs, lang = self.transcriber.transcribe(path, end - start, language or detected)
            detected = detected or lang
            found += [Segment(s.start + start, s.end + start, s.text) for s in segs if s.text.strip()]
        segs = clean(found, duration)
        self.store.save_transcript(nid, segs, detected, getattr(self.transcriber, "name", "custom"))
        return segs, duration, truncated

    def _summarize(self, segs: list[Segment], duration: float) -> dict:
        if self.summarizer and segs:
            try:
                return self.summarizer.summarize(segs, duration)
            except (SummaryError, quota.OverLimit) as e:
                summary = local.summarize(segs, duration)
                summary["fallback_reason"] = str(e) if isinstance(e, SummaryError) else "free AI quota used up"
                return summary
        return local.summarize(segs, duration)


class Worker:
    """A loop that takes jobs one at a time. The web server starts a few; `minutes worker` runs one on its own."""

    def __init__(self, pipeline: Pipeline, idle_seconds: float = 1.0):
        self.pipeline = pipeline
        self.idle = idle_seconds
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.last_sweep = 0.0

    def tick(self) -> bool:
        now = time.monotonic()
        if now - self.last_sweep > 60:
            self.last_sweep = now
            try:
                self.pipeline.store.stale_recordings()
            except Exception:
                log.exception("sweeping stale recordings failed")
        return self.pipeline.run_once() is not None

    def run(self) -> None:
        while not self.stop.is_set():
            try:
                busy = self.tick()
            except Exception:
                log.exception("worker loop error")
                busy = False
            if not busy:
                self.stop.wait(self.idle)

    def start(self) -> Worker:
        self.thread = threading.Thread(target=self.run, name="minutes-worker", daemon=True)
        self.thread.start()
        return self

    def join(self, timeout: float = 10) -> None:
        self.stop.set()
        if self.thread:
            self.thread.join(timeout)


def drain(pipeline: Pipeline, limit: int = 1000) -> int:
    """Run jobs until none are left (tests and the CLI)."""
    n = 0
    while n < limit and pipeline.run_once():
        n += 1
    return n


def folder_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0
