"""One place to read the time, so tests and the audit can move it."""

from datetime import UTC, datetime

_fake: datetime | None = None


def now() -> datetime:
    """Naive UTC, the same in SQLite and Postgres."""
    if _fake is not None:
        return _fake
    return datetime.now(UTC).replace(tzinfo=None, microsecond=0)


def set_fake(value: datetime | None) -> None:
    global _fake
    _fake = value
