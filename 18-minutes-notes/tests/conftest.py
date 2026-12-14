from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minutes import audio
from minutes.config import Settings
from minutes.jobs import Pipeline, drain
from minutes.store import Store
from minutes.web import create_app

PASSWORD = "correct horse battery"
needs_ffmpeg = pytest.mark.skipif(not audio.available(), reason="ffmpeg is not installed")


def csrf_of(html: str) -> str:
    return re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)


def sign_up(client: TestClient, email: str) -> str:
    """Sign a person up through the real form and return their API CSRF token."""
    page = client.get("/signup")
    r = client.post(
        "/signup",
        data={"csrf": csrf_of(page.text), "email": email, "password": PASSWORD, "accept": "1"},
        follow_redirects=False,
    )
    assert r.status_code == 303, r.text[:300]
    return csrf_of(client.get("/").text)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings.for_tests(tmp_path / "data")


@pytest.fixture
def store(settings) -> Store:
    return Store(settings)


@pytest.fixture
def pipeline(store) -> Pipeline:
    return Pipeline(store, use_default_summarizer=False)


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
def run_jobs(pipeline):
    return lambda: drain(pipeline)


@pytest.fixture
def tone(tmp_path):
    def make(seconds: float, fmt: str = "ogg", title: str | None = None) -> Path:
        return audio.tone(tmp_path / f"tone-{seconds}-{title}.{fmt}", seconds, title=title, fmt=fmt)

    return make
