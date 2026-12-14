"""A load test that runs the real website and real background workers against real audio files (made with ffmpeg),
with a stand-in for the speech model. The stand-in reads a tag hidden in each audio file, so the test can tell
whether every transcript belongs to the person who recorded it.

Phase 1: many people at once, over HTTP. Half record live (the audio arrives in pieces, some sent twice, some out
of order), half upload files. Long files are cut into pieces. Every way to reach someone else's note is tried.
Phase 2: a worker dies half way through a note; another picks it up after the lease runs out.
Phase 3: two workers share one queue; no note may be transcribed twice.
Phase 4: a recording whose browser vanished is finished automatically.
"""

from __future__ import annotations

import asyncio
import math
import random
import re
import shutil
import socket
import statistics
import tempfile
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import httpx
import uvicorn
from sqlalchemy import select

from . import audio, clock
from .config import Settings
from .db import segments as seg_table
from .db import users as user_table
from .jobs import Crash, Pipeline, Worker, drain
from .store import MAX_CHUNK_BYTES, Store
from .transcribe.base import Segment, Transcriber

PASSWORD = "correct horse battery"


class TagTranscriber(Transcriber):
    """Stands in for Whisper: one sentence every 10 seconds naming the file's tag and the time, plus one task."""

    name = "fake:tag"

    def __init__(self, delay: float = 0.05):
        self.delay = delay
        self.calls: Counter[tuple[str, str]] = Counter()
        self.lock = threading.Lock()

    def transcribe(self, path: Path, duration: float, language: str | None):
        tag = audio.probe(path)["tags"].get("title", "untagged")
        with self.lock:
            self.calls[(tag, path.name)] += 1
        time.sleep(self.delay)
        out = []
        t = 0.0
        while t < duration - 0.5:
            out.append(Segment(t, min(duration, t + 4.5), f"This is recording {tag} at second {int(t)}."))
            t += 10
        if path.name in ("audio.ogg", "piece0000.ogg") and duration > 9:
            out.insert(1, Segment(5, 8.5, f"Aigerim will send the report for {tag} by Friday."))
        return out, "en"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, app):
        self.port = _free_port()
        config = uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning", timeout_keep_alive=30)
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        for _ in range(400):
            if self.server.started:
                break
            time.sleep(0.05)
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=15)


@dataclass
class Job:
    person: int
    tag: str
    seconds: float
    mode: str  # record | upload
    keep: bool
    note_id: str | None = None
    queued_at: float = 0.0
    done_at: float | None = None
    status: str | None = None
    read_retries: int = 0


@dataclass
class Person:
    n: int
    base: str
    client: httpx.AsyncClient = None
    csrf: str = ""
    jobs: list[Job] = field(default_factory=list)

    @property
    def email(self) -> str:
        return f"person{self.n}@example.com"

    async def signup(self) -> None:
        self.client = httpx.AsyncClient(base_url=self.base, timeout=120)
        page = await self.client.get("/signup")
        token = re.search(r'name="csrf-token" content="([^"]+)"', page.text).group(1)
        r = await self.client.post(
            "/signup", data={"csrf": token, "email": self.email, "password": PASSWORD, "accept": "1"}
        )
        assert r.status_code == 303, r.text[:300]
        home = await self.client.get("/")
        self.csrf = re.search(r'name="csrf-token" content="([^"]+)"', home.text).group(1)

    def h(self) -> dict:
        return {"x-csrf-token": self.csrf}


class Probes:
    def __init__(self):
        self.results: list[dict] = []

    def check(self, name: str, expected, got, ok: bool | None = None) -> None:
        self.results.append(
            {"probe": name, "expected": expected, "got": got, "ok": expected == got if ok is None else ok}
        )


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, math.ceil(q * len(s)) - 1)]


async def _record(p: Person, job: Job, path: Path, rng: random.Random, probes: Probes) -> None:
    r = await p.client.post("/api/notes", json={"consent": True, "keep_audio": job.keep}, headers=p.h())
    if r.status_code != 200:
        job.status = f"start {r.status_code}"
        return
    job.note_id = r.json()["id"]
    data = path.read_bytes()
    pieces, i = [], 0
    while i < len(data):
        size = rng.randint(4_000, 24_000)
        pieces.append(data[i : i + size])
        i += size
    url = f"/api/notes/{job.note_id}/chunks"
    for seq, piece in enumerate(pieces):
        if seq == 2 and len(pieces) > 3 and job.person % 3 == 0:  # a piece arrives early (out of order)
            r = await p.client.put(f"{url}/{seq + 1}", content=pieces[seq + 1], headers=p.h())
            probes.check(
                "chunk sent out of order is refused with the expected number",
                (409, seq),
                (r.status_code, r.json().get("next_seq")),
            )
        r = await p.client.put(f"{url}/{seq}", content=piece, headers=p.h())
        if r.status_code != 200:
            job.status = f"chunk {r.status_code}"
            return
        if rng.random() < 0.15:  # the browser didn't hear the answer and sends it again
            r2 = await p.client.put(f"{url}/{seq}", content=piece, headers=p.h())
            probes.check("a piece sent twice is ignored", (200, seq + 1), (r2.status_code, r2.json().get("next_seq")))
        await asyncio.sleep(rng.uniform(0, 0.01))
    r = await p.client.post(f"/api/notes/{job.note_id}/finish", headers=p.h())
    job.queued_at = time.monotonic()
    if job.person % 4 == 0:
        r2 = await p.client.post(f"/api/notes/{job.note_id}/finish", headers=p.h())
        probes.check("pressing Stop twice is harmless", 200, r2.status_code)
    if r.status_code != 200:
        job.status = f"finish {r.status_code}"


async def _upload(p: Person, job: Job, path: Path) -> None:
    files = {"file": (path.name, path.read_bytes(), "application/octet-stream")}
    data = {"consent": "1", "keep_audio": "1" if job.keep else "", "language": "en"}
    r = await p.client.post("/api/notes/upload", files=files, data=data, headers=p.h())
    job.queued_at = time.monotonic()
    if r.status_code != 200:
        job.status = f"upload {r.status_code} {r.text[:120]}"
        return
    job.note_id = r.json()["id"]


async def _wait(p: Person, job: Job, deadline: float) -> None:
    while time.monotonic() < deadline:
        try:
            r = await p.client.get(f"/api/notes/{job.note_id}")
        except httpx.TransportError:
            # the server closed an idle keep-alive connection just as it was reused; a browser retries a read too
            job.read_retries += 1
            await asyncio.sleep(0.25)
            continue
        st = r.json().get("status")
        if st in ("done", "error"):
            job.status, job.done_at = st, time.monotonic()
            return
        await asyncio.sleep(0.25)
    job.status = "timeout"


async def phase_http(settings: Settings, store: Store, files: dict, users: int, rng: random.Random) -> dict:
    from .web import create_app

    transcriber = TagTranscriber()
    pipeline = Pipeline(store, transcriber=transcriber, use_default_summarizer=False)
    app = create_app(settings, store, pipeline, workers=settings.workers)
    probes = Probes()
    with Server(app) as base:
        people = [Person(n, base) for n in range(users)]
        await asyncio.gather(*(p.signup() for p in people))
        for p in people:
            for k in range(2):
                seconds = rng.choice([20, 75, 150])
                fmt = rng.choice(["webm", "ogg", "mp3", "wav"]) if (p.n + k) % 2 else "webm"
                mode = "record" if (p.n + k) % 2 == 0 else "upload"
                p.jobs.append(Job(p.n, f"P{p.n}N{k}-{rng.randrange(16**6):06x}", seconds, mode, keep=(p.n % 5 == 0)))
                p.jobs[-1].fmt = fmt  # type: ignore[attr-defined]

        def make(job: Job) -> Path:
            return audio.tone(files["dir"] / f"{job.tag}.{job.fmt}", job.seconds, 300 + job.person, job.tag, job.fmt)  # type: ignore[attr-defined]

        made = await asyncio.gather(*(asyncio.to_thread(make, j) for p in people for j in p.jobs))
        paths = dict(zip([j.tag for p in people for j in p.jobs], made, strict=True))

        started = time.monotonic()

        async def person_flow(p: Person):
            for job in p.jobs:
                if job.mode == "record":
                    await _record(p, job, paths[job.tag], rng, probes)
                else:
                    await _upload(p, job, paths[job.tag])

        await asyncio.gather(*(person_flow(p) for p in people))
        sent_at = time.monotonic()
        deadline = sent_at + 300
        await asyncio.gather(*(_wait(p, j, deadline) for p in people for j in p.jobs if j.note_id))
        finished_at = time.monotonic()

        # ------------------------------------------------ everything that must be refused
        a, b = people[0], people[1]
        a_note = a.jobs[0].note_id
        anon = httpx.AsyncClient(base_url=base, timeout=30)
        for name, req, expected in [
            ("someone else's note", b.client.get(f"/api/notes/{a_note}"), 404),
            ("someone else's export", b.client.get(f"/api/notes/{a_note}/export/md"), 404),
            ("someone else's audio", b.client.get(f"/api/notes/{a_note}/audio"), 404),
            (
                "adding audio to someone else's note",
                b.client.put(f"/api/notes/{a_note}/chunks/0", content=b"x", headers=b.h()),
                404,
            ),
            (
                "renaming someone else's note",
                b.client.patch(f"/api/notes/{a_note}", json={"title": "mine"}, headers=b.h()),
                404,
            ),
            ("deleting someone else's note", b.client.delete(f"/api/notes/{a_note}", headers=b.h()), 404),
            ("retrying someone else's note", b.client.post(f"/api/notes/{a_note}/retry", json={}, headers=b.h()), 404),
            ("note id with a path in it", a.client.get("/api/notes/..%2F..%2Fetc"), 404),
            ("not signed in", anon.get("/api/notes"), 401),
            ("no CSRF header", a.client.post("/api/notes", json={"consent": True}), 403),
            (
                "recording without confirming consent",
                a.client.post("/api/notes", json={"consent": False}, headers=a.h()),
                400,
            ),
            (
                "recording with consent as a string",
                a.client.post("/api/notes", json={"consent": "yes"}, headers=a.h()),
                400,
            ),
            (
                "upload without confirming consent",
                a.client.post(
                    "/api/notes/upload", files={"file": ("a.wav", paths[a.jobs[0].tag].read_bytes())}, headers=a.h()
                ),
                400,
            ),
            (
                "upload that isn't audio",
                a.client.post(
                    "/api/notes/upload",
                    files={"file": ("a.mp3", b"%PDF-1.4 not audio" * 50)},
                    data={"consent": "1"},
                    headers=a.h(),
                ),
                400,
            ),
            ("unknown export format", a.client.get(f"/api/notes/{a_note}/export/exe"), 404),
        ]:
            r = await req
            probes.check(name, expected, r.status_code)
        r = await a.client.get(f"/api/notes/{a_note}")
        probes.check(
            "note still there after the attempts above",
            ("done", a.jobs[0].tag in str(r.json())),
            (r.json().get("status"), True),
        )

        # a piece that's too big, and an export before the note is done
        r = await a.client.post("/api/notes", json={"consent": True}, headers=a.h())
        big_id = r.json()["id"]
        r = await a.client.put(f"/api/notes/{big_id}/chunks/0", content=b"\0" * (MAX_CHUNK_BYTES + 1), headers=a.h())
        probes.check("a piece bigger than the limit", 413, r.status_code)
        r = await a.client.get(f"/api/notes/{big_id}/export/pdf")
        probes.check("export before the note is done", 409, r.status_code)
        await a.client.delete(f"/api/notes/{big_id}", headers=a.h())

        # the daily note limit (this person has started 3 notes; the limit in this test is 5)
        codes = []
        for _ in range(3):
            r = await a.client.post("/api/notes", json={"consent": True}, headers=a.h())
            codes.append(r.status_code)
            if r.status_code == 200:
                await a.client.delete(f"/api/notes/{r.json()['id']}", headers=a.h())
        probes.check("daily note limit", [200, 200, 429], codes)

        # exports of a finished note
        for fmt in ("md", "txt", "srt", "vtt", "pdf"):
            r = await a.client.get(f"/api/notes/{a_note}/export/{fmt}")
            ok = r.status_code == 200 and (
                r.content.startswith(b"%PDF") if fmt == "pdf" else a.jobs[0].tag.encode() in r.content
            )
            probes.check(f"export {fmt}", True, ok)

        notes = {}
        for p in people:
            for j in p.jobs:
                if j.note_id:
                    notes[j.note_id] = (await p.client.get(f"/api/notes/{j.note_id}")).json()
        for p in people:
            await p.client.aclose()
        await anon.aclose()

    # ------------------------------------------------ what came out
    jobs = [j for p in people for j in p.jobs]
    leaks = wrong_pieces = dupes = bad_actions = minutes_wrong = audio_wrong = 0
    with store.engine.connect() as conn:
        for j in jobs:
            n = notes.get(j.note_id or "", {})
            if n.get("status") != "done":
                continue
            texts = " ".join(s["text"] for s in n["segments"])
            others = set(re.findall(r"recording (\S+?) at", texts)) - {j.tag}
            leaks += bool(others)
            expected = math.ceil((n["duration"] - 0.5) / 10)
            got = sum(1 for s in n["segments"] if s["text"].startswith("This is recording"))
            wrong_pieces += got != expected
            idx = [r.idx for r in conn.execute(select(seg_table.c.idx).where(seg_table.c.note_id == j.note_id))]
            dupes += len(idx) != len(set(idx)) or len({(s["start"], s["text"]) for s in n["segments"]}) != len(
                n["segments"]
            )
            acts = n["summary"]["action_items"]
            bad_actions += not any(a["owner"] == "Aigerim" and j.tag in a["task"] for a in acts)
            audio_wrong += n["has_audio"] != j.keep
        rows = {p.email: conn.execute(select(user_table).where(user_table.c.email == p.email)).first() for p in people}
    # usage_summary opens its own connection, so it runs after this one is closed (SQLite has one writer lock)
    for p in people:
        charged = store.usage_summary(rows[p.email])["minutes_today"]
        expected = sum(max(1, math.ceil(notes[j.note_id]["duration"] / 60)) for j in p.jobs if j.note_id in notes)
        minutes_wrong += charged != expected
    leftovers = [
        str(x.relative_to(settings.data_dir))
        for x in settings.data_dir.rglob("*")
        if x.is_file() and (x.name == "source" or x.parent.name in ("pieces", "incoming"))
    ]
    per_minute = [
        (j.done_at - j.queued_at) / max(j.seconds / 60, 0.5) for j in jobs if j.done_at and j.status == "done"
    ]
    waits = [j.done_at - j.queued_at for j in jobs if j.done_at]
    return {
        "people": users,
        "notes": len(jobs),
        "recorded_live": sum(j.mode == "record" for j in jobs),
        "uploaded": sum(j.mode == "upload" for j in jobs),
        "audio_minutes": round(sum(j.seconds for j in jobs) / 60, 1),
        "done": sum(j.status == "done" for j in jobs),
        "not_done": [f"{j.tag}: {j.status}" for j in jobs if j.status != "done"],
        "cross_person_leaks": leaks,
        "transcripts_with_missing_or_extra_parts": wrong_pieces,
        "notes_with_duplicate_segments": dupes,
        "notes_missing_the_action_item": bad_actions,
        "people_charged_wrong_minutes": minutes_wrong,
        "notes_with_wrong_audio_kept": audio_wrong,
        "leftover_temp_files": leftovers,
        "pieces_transcribed": sum(transcriber.calls.values()),
        "pieces_transcribed_twice": sum(1 for v in transcriber.calls.values() if v > 1),
        "send_seconds": round(sent_at - started, 2),
        "drain_seconds": round(finished_at - sent_at, 2),
        "wait_p50_s": round(_pct(waits, 0.5), 2),
        "wait_p95_s": round(_pct(waits, 0.95), 2),
        "seconds_per_audio_minute_median": round(statistics.median(per_minute), 2) if per_minute else None,
        "status_reads_retried_after_a_dropped_connection": sum(j.read_retries for j in jobs),
        "probes": probes.results,
    }


def _queue_upload(store: Store, user, src: Path, title: str) -> str:
    nid = store.create_note(user, "upload", True, "en", title)
    tmp = store.settings.data_dir / f"{nid}.tmp"
    shutil.copy(src, tmp)
    store.save_upload(user.id, nid, tmp, tmp.stat().st_size)
    return nid


def _user(store: Store, email: str):
    store.signup(email, PASSWORD)
    with store.engine.connect() as conn:
        return conn.execute(select(user_table).where(user_table.c.email == email)).first()


def phase_crash(store: Store, files: dict) -> dict:
    """A worker stops dead while transcribing part 2 of 3. After the lease runs out, another worker finishes it."""
    user = _user(store, "crash@example.com")
    src = audio.tone(files["dir"] / "crash.ogg", 150, 500, "CRASH-1", "ogg")
    nid = _queue_upload(store, user, src, "crash test")
    t1 = TagTranscriber(delay=0)
    first = Pipeline(store, transcriber=t1, use_default_summarizer=False)
    first.crash_at = "Transcribing part 2"
    crashed = False
    try:
        first.run_once()
    except Crash:
        crashed = True
    claimed_too_early = Pipeline(store, transcriber=t1, use_default_summarizer=False).run_once()
    clock.set_fake(clock.now() + timedelta(seconds=store.settings.lease_seconds + 5))
    try:
        t2 = TagTranscriber(delay=0)
        second = Pipeline(store, transcriber=t2, use_default_summarizer=False)
        took = second.run_once()
        note = store.note(user.id, nid)
        charged = store.usage_summary(user)["minutes_today"]
    finally:
        clock.set_fake(None)
    # each piece restarts its own "at second N" count, so a duplicate is the same text at the same start time
    texts = [(s["start"], s["text"]) for s in note["segments"] if s["text"].startswith("This is recording")]
    return {
        "worker_stopped_mid_note": crashed,
        "another_worker_took_it_before_the_lease_ran_out": claimed_too_early is not None,
        "picked_up_after_lease": took == nid,
        "status": note["status"],
        "segments_expected": 15,
        "segments_found": len(texts),
        "duplicate_segments": len(texts) - len(set(texts)),
        "minutes_charged": charged,
        "minutes_expected": 3,
    }


def phase_two_workers(store: Store, files: dict, notes: int = 16) -> dict:
    user = _user(store, "queue@example.com")
    store.settings.limits.notes_per_day = 10_000
    store.settings.limits.audio_minutes_per_day = 100_000
    ids = []
    for i in range(notes):
        src = audio.tone(files["dir"] / f"q{i}.ogg", 75, 600 + i, f"Q{i}", "ogg")
        ids.append(_queue_upload(store, user, src, f"queue {i}"))
    t = TagTranscriber(delay=0.03)
    workers = [
        Worker(Pipeline(store, transcriber=t, use_default_summarizer=False), idle_seconds=0.05).start()
        for _ in range(2)
    ]
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if all(store.note(user.id, n)["status"] in ("done", "error") for n in ids):
            break
        time.sleep(0.2)
    for w in workers:
        w.join()
    done = sum(store.note(user.id, n)["status"] == "done" for n in ids)
    return {
        "notes": notes,
        "done": done,
        "pieces_transcribed": sum(t.calls.values()),
        "pieces_expected": notes * 2,
        "pieces_transcribed_twice": sum(1 for v in t.calls.values() if v > 1),
    }


def phase_stale(store: Store, files: dict) -> dict:
    """The browser closed mid-recording. After 20 quiet minutes the recording is finished and transcribed anyway."""
    user = _user(store, "stale@example.com")
    nid = store.create_note(user, "record", True, None)
    data = audio.tone(files["dir"] / "stale.webm", 20, 700, "STALE-1", "webm").read_bytes()
    store.append_chunk(user.id, nid, 0, data[: len(data) // 2])
    store.append_chunk(user.id, nid, 1, data[len(data) // 2 :])
    early = store.stale_recordings()
    clock.set_fake(clock.now() + timedelta(minutes=store.settings.stale_recording_minutes + 1))
    try:
        late = store.stale_recordings()
    finally:
        clock.set_fake(None)
    drain(Pipeline(store, transcriber=TagTranscriber(delay=0), use_default_summarizer=False))
    note = store.note(user.id, nid)
    return {
        "finished_too_early": nid in early,
        "finished_after_quiet_period": nid in late,
        "status": note["status"],
        "has_transcript": any("STALE-1" in s["text"] for s in note["segments"]),
    }


def run(users: int = 24, database_url: str | None = None, seed: int = 18, workers: int = 3) -> dict:
    rng = random.Random(seed)
    if not audio.available():
        raise RuntimeError("ffmpeg and ffprobe are needed for the load test")
    work = Path(tempfile.mkdtemp(prefix="minutes-load-"))
    try:
        (work / "audio").mkdir()
        files = {"dir": work / "audio"}
        url = database_url or f"sqlite:///{work / 'load.db'}"
        settings = Settings.for_tests(work / "data", database_url=url, piece_minutes=1, workers=workers)
        settings.limits.notes_per_day = 5
        settings.signups_per_ip_hour = settings.logins_per_ip_15min = 10_000  # everyone comes from 127.0.0.1 here
        store = Store(settings)
        if database_url:  # start from empty tables on a shared Postgres
            from .db import metadata

            metadata.drop_all(store.engine)
            metadata.create_all(store.engine)
        result = {"database": "postgres" if url.startswith("postgresql") else "sqlite", "workers": workers}
        result["http"] = asyncio.run(phase_http(settings, store, files, users, rng))
        result["crash"] = phase_crash(store, files)
        result["two_workers"] = phase_two_workers(store, files)
        result["stale"] = phase_stale(store, files)
        store.engine.dispose()
        return result
    finally:
        shutil.rmtree(work, ignore_errors=True)
