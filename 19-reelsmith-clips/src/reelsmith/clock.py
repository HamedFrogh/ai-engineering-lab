"""One place to read the time, so tests can move it."""

from datetime import UTC, datetime

_fake: datetime | None = None


def now() -> datetime:
    """Naive UTC with microseconds, the same in SQLite and Postgres (limits use sliding windows)."""
    if _fake is not None:
        return _fake
    return datetime.now(UTC).replace(tzinfo=None)


def set_fake(value: datetime | None) -> None:
    global _fake
    _fake = value
