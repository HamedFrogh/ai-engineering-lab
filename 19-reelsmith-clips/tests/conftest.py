from __future__ import annotations

import json
import random
import re
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from reelsmith import clock, media
from reelsmith.config import Settings
from reelsmith.evaluation import build_talk
from reelsmith.jobs import Pipeline, drain
from reelsmith.store import Store
from reelsmith.transcript import to_srt
from reelsmith.web import create_app

PASSWORD = "correct horse battery"
needs_ffmpeg = pytest.mark.skipif(not media.available(), reason="ffmpeg is not installed")
needs_espeak = pytest.mark.skipif(shutil.which("espeak-ng") is None, reason="espeak-ng is not installed")


def csrf_of(html: str) -> str:
    return re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)


def sign_up(client: TestClient, email: str) -> str:
    page = client.get("/signup")
    r = client.post(
        "/signup",
        data={"csrf": csrf_of(page.text), "email": email, "password": PASSWORD, "accept": "1"},
        follow_redirects=False,
    )
    assert r.status_code == 303, r.text[:300]
    return csrf_of(client.get("/app").text)


@pytest.fixture(autouse=True)
def real_clock():
    yield
    clock.set_fake(None)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings.for_tests(tmp_path / "data")


@pytest.fixture
def store(settings) -> Store:
    return Store(settings)


@pytest.fixture
def pipeline(store) -> Pipeline:
    return Pipeline(store)


@pytest.fixture
def run_jobs(pipeline):
    return lambda: drain(pipeline)


@pytest.fixture
def app(settings, store, pipeline):
    return create_app(settings, store, pipeline, workers=0)


@pytest.fixture
def client(app):
    with TestClient(app) as c:
        yield c


@pytest.fixture
def user(client):
    client.headers["x-csrf-token"] = sign_up(client, "ana@example.com")
    return client


@pytest.fixture
def uid(store) -> int:
    return store.signup("ana@example.com", PASSWORD)


@pytest.fixture(scope="session")
def talk_files(tmp_path_factory):
    """A 150 s test-pattern video with a tone, and SRT captions of a talk with known highlights."""
    if not media.available():
        pytest.skip("ffmpeg is not installed")
    folder = tmp_path_factory.mktemp("talk")
    talk = build_talk(random.Random(3), "en", segments=10, highlights=3)
    seconds = min(150.0, talk.duration)
    words = [w for w in talk.words if w.end < seconds]
    cues, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) == 7:
            cues.append((cur[0].start, cur[-1].end, " ".join(x.text for x in cur)))
            cur = []
    video = media.synth_video(folder / "talk.mp4", seconds, width=480, height=270)
    srt = folder / "talk.srt"
    srt.write_text(to_srt(cues))
    words_json = folder / "talk.mp4.words.json"
    words_json.write_text(json.dumps([w.to_list() for w in words]))
    return {"video": video, "srt": srt, "seconds": seconds, "gold": talk.gold, "words": words}


@pytest.fixture
def staged(tmp_path, talk_files):
    """Copies of the talk files that the store may move."""

    def make(name: str = "upload") -> tuple[Path, Path]:
        v = tmp_path / f"{name}.mp4"
        s = tmp_path / f"{name}.srt"
        shutil.copy(talk_files["video"], v)
        shutil.copy(talk_files["srt"], s)
        return v, s

    return make


@pytest.fixture(scope="session")
def sample_dir(tmp_path_factory):
    """The site's demo video (a talking portrait that moves halfway through), built with espeak-ng."""
    if not media.available() or shutil.which("espeak-ng") is None:
        pytest.skip("ffmpeg or espeak-ng is not installed")
    from reelsmith.sample import make_sample

    folder = tmp_path_factory.mktemp("sample")
    report = make_sample(folder)
    assert (folder / "sample.mp4").exists() and (folder / "sample.words.json").exists()
    return folder, report
