from datetime import date, datetime

import pytest
from sqlalchemy import select, update

from quad import clock
from quad.config import for_tests
from quad.core import Quad
from quad.db import users

NOW = datetime(2026, 12, 14, 10, 0)
JPEG = b"\xff\xd8\xff\xe0" + b"card" * 200


@pytest.fixture(autouse=True)
def fixed_clock():
    clock.set_fake(NOW)
    yield
    clock.set_fake(None)


@pytest.fixture
def settings(tmp_path):
    return for_tests(database_url=f"sqlite:///{tmp_path / 'quad.db'}")


@pytest.fixture
def quad(settings):
    return Quad(settings)


def make_user(
    quad: Quad,
    email: str,
    birth: date = date(2004, 3, 1),
    verified: bool = True,
    profile: dict | None = None,
    dating: bool = False,
) -> int:
    """Sign up through the real flow, confirm the email, and (optionally) pass the card check."""
    quad.signup(email, "correct horse battery", birth, ip=email)
    uid = quad.verify_email(email, quad.mailer.last_code(email))
    if verified:
        with quad.engine.begin() as conn:
            conn.execute(update(users).where(users.c.id == uid).values(verified_until=datetime(2027, 8, 31, 23, 59)))
    if dating:
        quad.confirm_dating(uid)
    form = {"display_name": email.split("@")[0].title(), "friends_on": "1", "study_on": "1"}
    form.update(profile or {})
    quad.save_profile(uid, form)
    return uid


def make_admin(quad: Quad) -> int:
    quad.signup("admin@demo.edu", "correct horse battery", date(1990, 1, 1), ip="admin")
    return quad.verify_email("admin@demo.edu", quad.mailer.last_code("admin@demo.edu"))


def user_row(quad: Quad, uid: int):
    with quad.engine.connect() as conn:
        return conn.execute(select(users).where(users.c.id == uid)).mappings().first()
