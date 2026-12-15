"""Background work: finding clips in an uploaded video, and rendering a clip the person asked for.

Jobs are rows in the database with a lease, so a crashed worker's job is picked up again by the next one, and
any number of workers (threads or separate processes) can run side by side.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

from . import captions, highlights, media, reframe, speech
from .ai import AIError, Reranker
from .config import Settings
from .quota import OverLimit
from .security import new_id
from .store import NotFound, Store
from .transcript import TranscriptError, Word, clean, language_of, parse_captions, text_of, to_srt

log = logging.getLogger("reelsmith.jobs")

WATERMARK = "Made with Reelsmith"


class JobError(Exception):
    """A failure that won't go away if we try again (shown to the person)."""


def _info(project: dict) -> media.VideoInfo:
    return media.VideoInfo(
        duration=project["duration"],
        width=project["width"],
        height=project["height"],
        fps=project["fps"],
        has_audio=project["has_audio"],
        has_video=project["has_video"],
    )


class Pipeline:
    def __init__(
        self,
        store: Store,
        transcriber: speech.Transcriber | None = None,
        reranker: Reranker | None = None,
    ):
        self.store = store
        self.settings: Settings = store.settings
        self._transcriber = transcriber
        if reranker is None and self.settings.gemini_api_key:
            reranker = Reranker(
                self.settings.gemini_api_key,
                self.settings.gemini_model,
                self.settings.gemini_base,
                take_cap=lambda: store.take_provider("gemini"),
            )
        self.reranker = reranker

    @property
    def transcriber(self) -> speech.Transcriber:
        if self._transcriber is None:
            self._transcriber = speech.make(self.settings)
        return self._transcriber

    # ------------------------------------------------------------------ analysis
    def words_for(self, job: dict, src: Path, folder: Path, beat) -> tuple[list[Word], str | None, str]:
        duration = job["duration"]
        if job.get("words"):
            return speech.load_words(job["words"]), job.get("language"), job.get("transcriber") or "saved"
        if job.get("captions_name"):
            path = folder / job["captions_name"]
            try:
                words = parse_captions(path.read_text(encoding="utf-8", errors="replace"))
            except TranscriptError as e:
                raise JobError(str(e)) from e
            words = clean([w for w in words if w.start < duration], duration)
            return words, job.get("language") or language_of(text_of(words)), "your captions"
        if not job["has_audio"]:
            raise JobError("This video has no sound, so there's nothing to cut clips from. Upload captions with it.")
        beat("Listening to the video", 0.05)
        audio = folder / "audio.wav"
        media.extract_audio(src, audio, duration)
        side = folder / (job["source_name"] + ".words.json")  # demo transcriber: words prepared beside the video
        if side.exists():
            (folder / "audio.wav.words.json").write_text(side.read_text())
        beat("Writing down every word", 0.12)
        try:
            words, lang = self.transcriber.words(audio, duration, job.get("language"))
        finally:
            audio.unlink(missing_ok=True)
        return words, job.get("language") or lang, self.transcriber.name

    def analyze(self, job: dict) -> None:
        pid = job["id"]
        folder = self.store.folder(pid)
        src = folder / job["source_name"]
        if not src.exists():
            raise JobError("The uploaded video is missing. Upload it again.")
        info = _info(job)
        info.duration = media.probe(src).duration

        def beat(stage: str, progress: float) -> None:
            self.store.heartbeat(pid, stage, progress)

        words, language, transcriber = self.words_for(job, src, folder, beat)
        if len(words) < 20:
            raise JobError("Almost no speech was found in this video. Reelsmith finds clips in what people say.")
        self.store.save_words(pid, json.dumps([w.to_list() for w in words], ensure_ascii=False), language,
                              transcriber)  # fmt: skip
        beat("Finding the best moments", 0.45)
        n = highlights.how_many(job["duration"])
        pool = n * 2 if self.reranker else 0
        cands = highlights.pick(words, n, language=language, pool=pool)
        if not cands:
            raise JobError("No part of this video was long enough for a clip (clips are 15 to 60 seconds).")
        ranker = "local"
        if self.reranker and len(cands) > 1:
            try:
                cands = self.reranker.rerank(cands, n)
                ranker = self.reranker.name
            except (AIError, OverLimit) as e:
                log.info("AI re-ranking skipped for %s: %s", pid, e)
                cands = cands[:n]
        cands = cands[:n]
        clips_dir = folder / "clips"
        clips_dir.mkdir(exist_ok=True)
        found = []
        for k, c in enumerate(cands):
            beat(f"Framing clip {k + 1} of {len(cands)}", 0.5 + 0.5 * k / len(cands))
            p = reframe.plan(src, info, c.start, c.end)
            cid = new_id()
            thumb = clips_dir / f"{cid}.jpg"
            media.thumbnail(src, info, min(c.end - 0.1, c.start + 1.0), p.centre if p.layout == "track" else None,
                            thumb)  # fmt: skip
            found.append(
                c.as_dict()
                | {
                    "id": cid,
                    "plan": p.as_dict() | {"start": c.start, "end": c.end},
                    "thumb": thumb.name if thumb.exists() else None,
                }
            )
        self.store.finish_analysis(pid, found, ranker)

    # ------------------------------------------------------------------ render
    def render(self, job: dict) -> None:
        clip, project = job["clip"], job["project"]
        folder = self.store.folder(project["id"])
        if not project["source_name"] or not (folder / project["source_name"]).exists():
            raise JobError("The uploaded video was deleted after a while. Upload it again to make clips.")
        src = folder / project["source_name"]
        info = _info(project)
        start, end = clip["start"], clip["end"]
        plan = json.loads(clip["plan"]) if clip["plan"] else None
        layout = clip["layout"]
        new_plan = None
        if layout in ("auto", "track") and info.has_video:
            if not plan or abs(plan.get("start", -1) - start) > 0.01 or abs(plan.get("end", -1) - end) > 0.01:
                new_plan = reframe.plan(src, info, start, end).as_dict() | {"start": start, "end": end}
                plan = new_plan
            if layout == "auto":
                layout = plan["layout"]
        shots = [tuple(s) for s in plan["shots"]] if plan else []
        if layout == "track" and not shots:
            layout = "center"
        words = speech.load_words(project["words"])
        chs = captions.apply_edits(captions.chunks(words, start, end), json.loads(clip["edits"] or "{}"))
        W, H = self.settings.render_width, self.settings.render_height
        text = captions.ass(
            chs, start, end, W, H, style=clip["style"],
            hook=clip["hook"] if clip["show_hook"] else "",
            watermark=WATERMARK if clip["watermark"] else "",
        )  # fmt: skip
        clips_dir = folder / "clips"
        clips_dir.mkdir(exist_ok=True)
        stem = f"{clip['id']}-{clip['renders'] + 1}"
        ass_name = f"{stem}.ass"
        (clips_dir / ass_name).write_text(text, encoding="utf-8")
        out = clips_dir / f"{stem}.mp4"
        try:
            media.render(
                media.RenderSpec(
                    src=src, info=info, start=start, end=end, out=out, workdir=clips_dir, ass_name=ass_name,
                    layout=layout, shots=shots, width=W, height=H, preset=self.settings.render_preset,
                    crf=self.settings.render_crf,
                )
            )  # fmt: skip
        finally:
            (clips_dir / ass_name).unlink(missing_ok=True)
        (clips_dir / f"{stem}.srt").write_text(to_srt(captions.srt_cues(chs, start, end)), encoding="utf-8")
        old = clip.get("output_name")
        self.store.finish_render(clip["id"], out.name, new_plan)
        if old and old != out.name:
            (clips_dir / old).unlink(missing_ok=True)
            (clips_dir / (old.rsplit(".", 1)[0] + ".srt")).unlink(missing_ok=True)

    # ------------------------------------------------------------------ loop
    def run_once(self) -> str | None:
        """Do one job: a render first (someone is waiting on it), else an analysis. Returns what it did."""
        job = self.store.claim_render()
        if job:
            cid = job["clip"]["id"]
            try:
                self.render(job)
            except Exception as e:
                retry = not isinstance(e, JobError | media.MediaError)
                log.warning("render %s failed: %s", cid, e)
                self.store.fail_render(cid, _message(e), retry)
            return "render"
        job = self.store.claim_project()
        if job:
            pid = job["id"]
            try:
                self.analyze(job)
            except NotFound:
                pass  # deleted while working
            except Exception as e:
                retry = isinstance(e, speech.SpeechError) and e.retryable
                retry = retry or not isinstance(e, JobError | media.MediaError | speech.SpeechError)
                log.warning("analysis %s failed: %s", pid, e)
                self.store.fail_project(pid, _message(e), retry)
            return "analyze"
        return None


def _message(e: Exception) -> str:
    if isinstance(e, JobError | media.MediaError | speech.SpeechError):
        return str(e)
    return "Something went wrong while working on this. It will be tried again; if it keeps failing, write to us."


class Worker:
    """A loop that takes jobs one at a time. The web server starts some; `reelsmith worker` runs one on its own."""

    def __init__(self, pipeline: Pipeline, idle_seconds: float = 1.0):
        self.pipeline = pipeline
        self.idle = idle_seconds
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.last_sweep = 0.0

    def tick(self) -> bool:
        now = time.monotonic()
        if now - self.last_sweep > 3600:
            self.last_sweep = now
            try:
                self.pipeline.store.maintenance()
            except Exception:
                log.exception("maintenance failed")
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
        self.thread = threading.Thread(target=self.run, name="reelsmith-worker", daemon=True)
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
