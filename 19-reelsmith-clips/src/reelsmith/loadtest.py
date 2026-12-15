"""Many people at once: sign up, upload several videos together (more than their free minutes cover), get clips,
render some, while several workers run side by side and one worker dies holding a job.

What it checks:
- billing: every person's balance equals their free minutes minus what their accepted videos cost; nobody goes
  below zero, and exactly the uploads that didn't fit were refused (HTTP 402);
- no job is lost: every accepted video ends ready, every requested render ends done, including the job whose
  worker died (its lease runs out and another worker takes it);
- speed of the website while the workers are busy.

It runs the real website (in-process), real ffmpeg and real workers, on SQLite or on Postgres (--database).
"""

from __future__ import annotations

import random
import shutil
import statistics
import tempfile
import threading
import time
from datetime import timedelta
from pathlib import Path

from sqlalchemy import update

from . import clock, media
from .config import Settings
from .db import projects
from .evaluation import build_talk
from .jobs import Pipeline, Worker
from .store import Store, charge_for
from .transcript import to_srt

PASSWORD = "load test password"
GATES = {"max_p95_upload_ms": 8000, "max_p95_page_ms": 800}


def _talk_files(folder: Path, seconds: float) -> tuple[Path, Path, float]:
    talk = build_talk(random.Random(1), "en", segments=14, highlights=4)
    seconds = min(seconds, talk.duration)
    words = [w for w in talk.words if w.end < seconds]
    cues = [
        (c[0].start, c[-1].end, " ".join(w.text for w in c))
        for c in (words[i : i + 7] for i in range(0, len(words), 7))
    ]
    srt = folder / "talk.srt"
    srt.write_text(to_srt(cues))
    video = media.synth_video(folder / "talk.mp4", seconds, width=192, height=108)
    return video, srt, media.probe(video).duration


def run(users: int = 16, uploads_each: int = 3, workers: int = 3, database_url: str | None = None) -> dict:
    from fastapi.testclient import TestClient

    from .web import create_app

    tmp = Path(tempfile.mkdtemp(prefix="reelsmith-load-"))
    try:
        settings = Settings.for_tests(tmp / "data")
        settings.database_url = database_url or f"sqlite:///{tmp / 'load.db'}"
        settings.lease_seconds = 600
        settings.queued_renders_per_user = 6
        settings.signups_per_ip_hour = settings.logins_per_ip_15min = 100_000  # everyone comes from one address here
        store = Store(settings)
        video, srt, seconds = _talk_files(tmp, 330)  # about 5.5 minutes: 6 minutes charged, two fit in 15 free
        cost = charge_for(seconds)
        fit = min(uploads_each, (settings.free_minutes * 60) // cost)
        app = create_app(settings, store, Pipeline(store), workers=0)
        upload_ms: list[float] = []
        page_ms: list[float] = []
        statuses: dict[int, int] = {}
        lock = threading.Lock()
        problems: list[str] = []
        clients: list = []

        def person(i: int) -> None:
            c = TestClient(app)
            clients.append(c)
            page = c.get("/signup")
            csrf = page.text.split('name="csrf-token" content="', 1)[1].split('"', 1)[0]
            r = c.post("/signup", data={"csrf": csrf, "email": f"p{i}@load.test", "password": PASSWORD, "accept": "1"},
                       follow_redirects=False)  # fmt: skip
            if r.status_code != 303:
                problems.append(f"signup {i}: {r.status_code}")
                return
            c.headers["x-csrf-token"] = c.get("/app").text.split('name="csrf-token" content="', 1)[1].split('"', 1)[0]

            def one(k: int) -> None:
                t = time.perf_counter()
                with open(video, "rb") as v, open(srt, "rb") as s:
                    r = c.post("/api/projects", files={"file": ("talk.mp4", v), "captions": ("talk.srt", s)},
                               data={"rights": "1", "title": f"Talk {k}"})  # fmt: skip
                with lock:
                    upload_ms.append((time.perf_counter() - t) * 1000)
                    statuses[r.status_code] = statuses.get(r.status_code, 0) + 1

            ups = [threading.Thread(target=one, args=(k,)) for k in range(uploads_each)]
            for t in ups:
                t.start()
            for t in ups:
                t.join()

        start = time.perf_counter()
        people = [threading.Thread(target=person, args=(i,)) for i in range(users)]
        for t in people:
            t.start()
        for t in people:
            t.join()
        abandoned = store.claim_project()  # a worker that dies: it takes a job and never comes back
        running = [Worker(Pipeline(store), idle_seconds=0.1).start() for _ in range(workers)]

        def wait_for(cond, limit: float) -> bool:
            end = time.monotonic() + limit
            while time.monotonic() < end:
                if cond():
                    return True
                probe_page()
                time.sleep(0.25)
            return cond()

        probe_client = clients[0] if clients else None

        def probe_page() -> None:
            if probe_client is None:
                return
            t = time.perf_counter()
            probe_client.get("/api/projects")
            page_ms.append((time.perf_counter() - t) * 1000)

        def waiting() -> int:
            return store.stats()["videos_waiting"]

        # the other workers finish everything else; then the dead worker's lease runs out
        wait_for(lambda: waiting() <= (1 if abandoned else 0), 600)
        recovered = False
        if abandoned:
            with store.engine.begin() as conn:
                conn.execute(
                    update(projects)
                    .where(projects.c.id == abandoned["id"])
                    .values(lease_until=clock.now() - timedelta(seconds=1))
                )
            recovered = wait_for(lambda: waiting() == 0, 300)
        analysed_at = time.perf_counter()

        # everyone renders their best clip of each video
        asked = 0
        for row in store.admin_users():
            for p in store.projects(row["id"]):
                full = store.project(row["id"], p["id"])
                if full["clips"]:
                    store.queue_render(row["id"], full["clips"][0]["id"])
                    asked += 1
        wait_for(lambda: store.stats()["renders_waiting"] == 0, 600)
        for w in running:
            w.join(5)
        done = time.perf_counter()

        # ------------------------------------------------------------------ checks
        mismatches = negatives = not_ready = 0
        rendered = 0
        accepted = 0
        for row in store.admin_users():
            ps = store.projects(row["id"])
            accepted += len(ps)
            spent = sum(p["charged_minutes"] * 60 for p in ps if p["status"] != "error")
            bal = store.balance(row["id"])
            if bal != settings.free_minutes * 60 - spent:
                mismatches += 1
            if bal < 0:
                negatives += 1
            for p in ps:
                if p["status"] != "ready":
                    not_ready += 1
                full = store.project(row["id"], p["id"])
                rendered += sum(1 for c in full["clips"] if c["status"] == "done" and c["has_output"])
        for c in clients:
            c.close()
        q = statistics.quantiles
        return {
            "database": "postgres" if settings.database_url.startswith("postgres") else "sqlite",
            "people": users,
            "uploads_each": uploads_each,
            "workers": workers,
            "video_seconds": round(seconds, 1),
            "uploads_accepted": accepted,
            "uploads_expected": users * fit,
            "refused_no_minutes": statuses.get(402, 0),
            "refused_expected": users * (uploads_each - fit),
            "other_errors": sum(v for k, v in statuses.items() if k not in (200, 402)) + len(problems),
            "billing_mismatches": mismatches,
            "negative_balances": negatives,
            "videos_not_ready": not_ready,
            "dead_worker_job_recovered": recovered,
            "renders_asked": asked,
            "renders_done": rendered,
            "p50_upload_ms": round(statistics.median(upload_ms), 1) if upload_ms else None,
            "p95_upload_ms": round(q(upload_ms, n=20)[-1], 1) if len(upload_ms) > 1 else None,
            "p95_page_ms_while_busy": round(q(page_ms, n=20)[-1], 1) if len(page_ms) > 1 else None,
            "analysis_seconds": round(analysed_at - start, 1),
            "total_seconds": round(done - start, 1),
            "problems": problems[:5],
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def failures(r: dict) -> list[str]:
    bad = []
    if r["uploads_accepted"] != r["uploads_expected"]:
        bad.append(f"{r['uploads_accepted']} uploads accepted, expected {r['uploads_expected']}")
    if r["refused_no_minutes"] != r["refused_expected"]:
        bad.append(f"{r['refused_no_minutes']} uploads refused for minutes, expected {r['refused_expected']}")
    for key in ("other_errors", "billing_mismatches", "negative_balances", "videos_not_ready"):
        if r[key]:
            bad.append(f"{key}: {r[key]}")
    if not r["dead_worker_job_recovered"]:
        bad.append("the job of the worker that died was not picked up again")
    if r["renders_done"] != r["renders_asked"]:
        bad.append(f"{r['renders_done']} of {r['renders_asked']} renders finished")
    if (r["p95_upload_ms"] or 0) > GATES["max_p95_upload_ms"]:
        bad.append(f"p95 upload {r['p95_upload_ms']} ms > {GATES['max_p95_upload_ms']}")
    if (r["p95_page_ms_while_busy"] or 0) > GATES["max_p95_page_ms"]:
        bad.append(f"p95 page {r['p95_page_ms_while_busy']} ms > {GATES['max_p95_page_ms']}")
    return bad


def markdown(r: dict) -> str:
    rows = [
        ("Database", r["database"]),
        ("People at once", r["people"]),
        ("Uploads each, at the same moment", f"{r['uploads_each']} videos of {r['video_seconds']} s"),
        ("Workers", f"{r['workers']} (plus one that dies holding a job)"),
        ("Uploads accepted", f"{r['uploads_accepted']} (expected {r['uploads_expected']})"),
        ("Refused: not enough minutes", f"{r['refused_no_minutes']} (expected {r['refused_expected']})"),
        ("Other errors", r["other_errors"]),
        ("Balances that don't add up", r["billing_mismatches"]),
        ("Balances below zero", r["negative_balances"]),
        ("Videos not finished", r["videos_not_ready"]),
        ("Dead worker's job picked up again", "yes" if r["dead_worker_job_recovered"] else "no"),
        ("Renders finished", f"{r['renders_done']} of {r['renders_asked']}"),
        ("Upload time p50 / p95", f"{r['p50_upload_ms']} / {r['p95_upload_ms']} ms"),
        ("Page time p95 while workers are busy", f"{r['p95_page_ms_while_busy']} ms"),
        ("All videos analysed after", f"{r['analysis_seconds']} s"),
        ("Everything done after", f"{r['total_seconds']} s"),
    ]
    lines = ["# Load test", "", "| | |", "|---|---|", *[f"| {a} | {b} |" for a, b in rows], ""]
    bad = failures(r)
    lines.append("All gates pass." if not bad else "Failed: " + "; ".join(bad))
    return "\n".join(lines) + "\n"
