"""Sliding-window limits kept in the database, so they hold across processes and restarts."""

from __future__ import annotations

import zlib
from datetime import timedelta

from sqlalchemy import delete, func, insert, select, text
from sqlalchemy.engine import Connection

from . import clock
from .db import is_postgres, rate_events


class RateLimited(Exception):
    def __init__(self, what: str):
        super().__init__(what)
        self.what = what


def hit(conn: Connection, key: str, limit: int, window: timedelta, what: str | None = None) -> None:
    """Count one event under `key`; raise RateLimited if that would go over `limit` in `window`.

    Call inside the same transaction as the action it limits. SQLite takes the write lock at
    BEGIN, and on Postgres an advisory lock on the key serialises concurrent callers.
    """
    if is_postgres(conn):
        conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": zlib.crc32(key.encode())})
    now = clock.now()
    since = now - window
    used = conn.execute(
        select(func.count()).select_from(rate_events).where(rate_events.c.key == key, rate_events.c.created_at > since)
    ).scalar_one()
    if used >= limit:
        raise RateLimited(what or key.split(":", 1)[0])
    conn.execute(insert(rate_events).values(key=key, created_at=now))


def count(conn: Connection, key: str, window: timedelta) -> int:
    since = clock.now() - window
    return conn.execute(
        select(func.count()).select_from(rate_events).where(rate_events.c.key == key, rate_events.c.created_at > since)
    ).scalar_one()


def purge(conn: Connection, older_than: timedelta = timedelta(days=2)) -> int:
    return conn.execute(delete(rate_events).where(rate_events.c.created_at < clock.now() - older_than)).rowcount
