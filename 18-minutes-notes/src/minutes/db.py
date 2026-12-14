"""Tables. SQLite for one small server, Postgres for anything bigger."""

from __future__ import annotations

import threading

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    event,
)
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

metadata = MetaData()

users = Table(
    "users",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("email", String(254), nullable=False, unique=True),
    Column("password_hash", String(200), nullable=False),
    Column("is_admin", Boolean, nullable=False, default=False),
    Column("disabled", Boolean, nullable=False, default=False),
    Column("daily_minutes", Integer),  # per-person override of the default limit
    Column("created_at", DateTime, nullable=False),
)

sessions = Table(
    "sessions",
    metadata,
    Column("token_hash", String(64), primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("csrf", String(64), nullable=False),
    Column("created_at", DateTime, nullable=False),
    Column("expires_at", DateTime, nullable=False),
)

# status: recording -> queued -> working -> done | error
notes = Table(
    "notes",
    metadata,
    Column("id", String(32), primary_key=True),  # random, so ids can't be guessed
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("title", String(200), nullable=False),
    Column("source", String(10), nullable=False),  # record | upload
    Column("status", String(12), nullable=False),
    Column("stage", String(40)),  # what the worker is doing, shown to the person
    Column("progress", Float, nullable=False, default=0.0),
    Column("consent_at", DateTime, nullable=False),  # when the person confirmed everyone knows
    Column("language", String(10)),  # requested ("auto" or a code) then detected
    Column("audio_name", String(200)),  # file in the data dir; None once deleted
    Column("audio_bytes", Integer, nullable=False, default=0),
    Column("next_seq", Integer, nullable=False, default=0),  # next recording chunk expected
    Column("keep_audio", Boolean, nullable=False, default=False),
    Column("duration", Float),  # seconds
    Column("transcriber", String(60)),
    Column("summarizer", String(60)),
    Column("summary", Text),  # JSON
    Column("error", String(500)),
    Column("attempts", Integer, nullable=False, default=0),
    Column("lease_until", DateTime),
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
    Index("ix_notes_user", "user_id", "created_at"),
    Index("ix_notes_status", "status", "lease_until"),
)

segments = Table(
    "segments",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("note_id", String(32), ForeignKey("notes.id", ondelete="CASCADE"), nullable=False),
    Column("idx", Integer, nullable=False),
    Column("start", Float, nullable=False),
    Column("end", Float, nullable=False),
    Column("text", Text, nullable=False),
    Index("ix_seg_note", "note_id", "idx", unique=True),
)

usage = Table(
    "usage",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("key", String(120), nullable=False),
    Column("amount", Integer, nullable=False, default=1),
    Column("created_at", DateTime, nullable=False),
    Index("ix_usage_key", "key", "created_at"),
)


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        memory = url in ("sqlite://", "sqlite:///:memory:")
        kwargs: dict = {"connect_args": {"check_same_thread": False, "timeout": 30}}
        if memory:
            kwargs["poolclass"] = StaticPool
        engine = create_engine(url, **kwargs)

        @event.listens_for(engine, "connect")
        def _on_connect(dbapi_conn, _record):
            dbapi_conn.isolation_level = None
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            if not memory:
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA synchronous=NORMAL")
            cur.close()

        # SQLite has one writer; queue threads on a lock instead of letting SQLite's busy handler sleep.
        lock = threading.Lock()

        @event.listens_for(engine, "begin")
        def _on_begin(conn):
            lock.acquire()
            try:
                conn.exec_driver_sql("BEGIN IMMEDIATE")
            except Exception:
                lock.release()
                raise

        @event.listens_for(engine, "commit")
        def _on_commit(conn):
            lock.release()

        @event.listens_for(engine, "rollback")
        def _on_rollback(conn):
            lock.release()

        return engine
    return create_engine(url, pool_size=10, max_overflow=10, pool_pre_ping=True)


def init(engine: Engine) -> None:
    metadata.create_all(engine)


def is_postgres(engine_or_conn) -> bool:
    return engine_or_conn.dialect.name == "postgresql"
