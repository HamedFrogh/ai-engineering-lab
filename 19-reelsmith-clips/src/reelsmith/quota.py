"""Usage counters kept in the database: per person (recordings, audio minutes) and per provider (requests).

Every check-and-record runs in one transaction that holds a lock (SQLite's write lock from BEGIN IMMEDIATE,
a Postgres advisory lock on the key), so many requests at once can't slip past a limit together.
"""

from __future__ import annotations

import zlib
from datetime import timedelta

from sqlalchemy import delete, func, insert, select, text
from sqlalchemy.engine import Connection

from . import clock
from .db import is_postgres, usage

MINUTE = timedelta(minutes=1)
DAY = timedelta(days=1)  # a rolling 24 hours: never more than the cap in any calendar day either


class OverLimit(Exception):
    def __init__(self, what: str, retry_after: int):
        super().__init__(what)
        self.what = what
        self.retry_after = retry_after


def _lock(conn: Connection, key: str) -> None:
    if is_postgres(conn):
        conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": zlib.crc32(key.encode())})


def used(conn: Connection, key: str, window: timedelta) -> int:
    since = clock.now() - window
    return int(
        conn.execute(
            select(func.coalesce(func.sum(usage.c.amount), 0)).where(usage.c.key == key, usage.c.created_at > since)
        ).scalar_one()
    )


def retry_after(conn: Connection, key: str, window: timedelta) -> int:
    """Seconds until the oldest event in the window falls out of it."""
    since = clock.now() - window
    oldest = conn.execute(
        select(func.min(usage.c.created_at)).where(usage.c.key == key, usage.c.created_at > since)
    ).scalar_one()
    if oldest is None:
        return 1
    return max(1, int((oldest + window - clock.now()).total_seconds()) + 1)


def take(conn: Connection, key: str, rules: list[tuple[int, timedelta]], what: str, amount: int = 1) -> None:
    """Record `amount` under `key` if every (limit, window) rule still has room; otherwise raise OverLimit."""
    _lock(conn, key)
    for limit, window in rules:
        if used(conn, key, window) + amount > limit:
            raise OverLimit(what, retry_after(conn, key, window))
    conn.execute(insert(usage).values(key=key, amount=amount, created_at=clock.now()))


def add(conn: Connection, key: str, amount: int) -> None:
    if amount > 0:
        conn.execute(insert(usage).values(key=key, amount=amount, created_at=clock.now()))


def purge(conn: Connection, older_than: timedelta = timedelta(days=2)) -> int:
    return conn.execute(delete(usage).where(usage.c.created_at < clock.now() - older_than)).rowcount
