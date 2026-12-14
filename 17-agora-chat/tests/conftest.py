from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from agora.config import Settings
from agora.store import Store
from agora.web import create_app

PASSWORD = "correct horse battery"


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


def events(text: str) -> list[dict]:
    import json

    return [json.loads(line[6:]) for line in text.split("\n") if line.startswith("data: ")]


@pytest.fixture
def settings() -> Settings:
    return Settings.for_tests()


@pytest.fixture
def app(settings):
    return create_app(settings, Store(settings))


@pytest.fixture
def client(app):
    with TestClient(app) as c:
        yield c


@pytest.fixture
def user(client):
    token = sign_up(client, "ana@example.com")
    client.headers["x-csrf-token"] = token
    return client
