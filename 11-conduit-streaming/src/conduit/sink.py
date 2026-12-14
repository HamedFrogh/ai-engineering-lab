"""The results store: SQLite tables for window results, late events, dead letters and the
processor's checkpoint.

Keeping the checkpoint (state plus source offsets) in the same database as the results is what
makes exactly-once possible: results and the position they were computed up to commit in one
transaction, so after a crash either both are there or neither is.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS windows (
    op TEXT, key TEXT, start INTEGER, end INTEGER,
    events INTEGER, purchases INTEGER, revenue_cents INTEGER, users INTEGER, version INTEGER,
    PRIMARY KEY (op, key, start)
);
CREATE TABLE IF NOT EXISTS late (
    op TEXT, start INTEGER, event_id TEXT, key TEXT, ts INTEGER, kind TEXT, revenue_cents INTEGER,
    PRIMARY KEY (op, start, event_id)
);
CREATE TABLE IF NOT EXISTS dead_letters (
    partition INTEGER, offset INTEGER, reason TEXT, raw TEXT,
    PRIMARY KEY (partition, offset)
);
CREATE TABLE IF NOT EXISTS checkpoint (id INTEGER PRIMARY KEY CHECK (id = 1), state TEXT);
"""

COLUMNS = ("op", "key", "start", "end", "events", "purchases", "revenue_cents", "users", "version")


class Sink:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.db.commit()

    # --- writes (all inside the current transaction until commit) ---
    def upsert(self, rows: list[tuple]) -> None:
        """Absolute values: replaying the same rows leaves the table unchanged."""
        self.db.executemany(
            "INSERT INTO windows VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(op, key, start) DO UPDATE SET "
            "events=excluded.events, purchases=excluded.purchases, revenue_cents=excluded.revenue_cents, "
            "users=excluded.users, version=excluded.version, end=excluded.end",
            rows,
        )

    def increment(self, rows: list[tuple]) -> None:
        """Deltas, the way a counter downstream is often fed. Replaying them counts twice."""
        self.db.executemany(
            "INSERT INTO windows VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(op, key, start) DO UPDATE SET "
            "events=events+excluded.events, purchases=purchases+excluded.purchases, "
            "revenue_cents=revenue_cents+excluded.revenue_cents, users=users+excluded.users, "
            "version=excluded.version",
            rows,
        )

    def add_late(self, rows: list[tuple]) -> None:
        self.db.executemany("INSERT OR IGNORE INTO late VALUES (?,?,?,?,?,?,?)", rows)

    def add_dead(self, rows: list[tuple]) -> None:
        self.db.executemany("INSERT OR IGNORE INTO dead_letters VALUES (?,?,?,?)", rows)

    def write_checkpoint(self, state: dict) -> None:
        self.db.execute(
            "INSERT INTO checkpoint VALUES (1, ?) ON CONFLICT(id) DO UPDATE SET state=excluded.state",
            (json.dumps(state, separators=(",", ":")),),
        )

    def commit(self) -> None:
        self.db.commit()

    def abandon(self) -> None:
        """What a crash does: everything not committed is gone."""
        self.db.rollback()
        self.db.close()

    def close(self) -> None:
        self.db.commit()
        self.db.close()

    # --- reads ---
    def load_checkpoint(self) -> dict | None:
        row = self.db.execute("SELECT state FROM checkpoint WHERE id = 1").fetchone()
        return json.loads(row[0]) if row else None

    def windows(self, op: str | None = None, key: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM windows WHERE 1=1", []
        if op:
            sql, args = sql + " AND op = ?", [*args, op]
        if key:
            sql, args = sql + " AND key = ?", [*args, key]
        rows = self.db.execute(sql + " ORDER BY op, key, start", args).fetchall()
        return [dict(zip(COLUMNS, r, strict=True)) for r in rows]

    def counts(self) -> dict:
        q = self.db.execute
        return {
            "windows": q("SELECT COUNT(*) FROM windows").fetchone()[0],
            "late": dict(q("SELECT op, COUNT(*) FROM late GROUP BY op").fetchall()),
            "dead_letters": q("SELECT COUNT(*) FROM dead_letters").fetchone()[0],
        }
