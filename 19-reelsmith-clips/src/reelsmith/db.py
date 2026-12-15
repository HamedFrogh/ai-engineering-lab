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
    Column("paid", Boolean, nullable=False, default=False),  # has bought minutes at least once: no watermark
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

# Minutes are kept as a ledger of seconds: the balance is the sum, and each entry has a unique reference
# ("signup:7", "analyze:<project>", "refund:<project>", "order:<id>"), so nothing is ever charged, refunded or
# credited twice, even when two requests race or a job is retried.
ledger = Table(
    "ledger",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("seconds", Integer, nullable=False),
    Column("reason", String(200), nullable=False),
    Column("ref", String(120), nullable=False, unique=True),
    Column("created_at", DateTime, nullable=False),
    Index("ix_ledger_user", "user_id", "created_at"),
)

# status: pending (waiting for the buyer to pay) -> claimed (buyer says paid) -> approved | rejected; or cancelled
orders = Table(
    "orders",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("pack", String(40), nullable=False),
    Column("minutes", Integer, nullable=False),
    Column("amount", Integer, nullable=False),
    Column("currency", String(3), nullable=False),
    Column("method", String(20), nullable=False),  # kaspi | international
    Column("reference", String(16), nullable=False, unique=True),  # what the buyer writes in the transfer comment
    Column("status", String(12), nullable=False),
    Column("payer_note", String(300)),
    Column("admin_note", String(300)),
    Column("created_at", DateTime, nullable=False),
    Column("decided_at", DateTime),
    Column("decided_by", Integer),
    Index("ix_orders_status", "status", "created_at"),
)

# status: queued -> working -> ready | error
projects = Table(
    "projects",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("title", String(200), nullable=False),
    Column("status", String(12), nullable=False),
    Column("stage", String(80)),
    Column("progress", Float, nullable=False, default=0.0),
    Column("source_name", String(60)),  # file in the project folder; None once deleted
    Column("source_bytes", Integer, nullable=False, default=0),
    Column("captions_name", String(60)),  # uploaded SRT/VTT, if any
    Column("duration", Float, nullable=False),  # seconds used (may be less than the file, if cut)
    Column("width", Integer, nullable=False, default=0),
    Column("height", Integer, nullable=False, default=0),
    Column("fps", Float, nullable=False, default=30.0),
    Column("has_audio", Boolean, nullable=False, default=True),
    Column("has_video", Boolean, nullable=False, default=True),
    Column("language", String(10)),
    Column("transcriber", String(60)),
    Column("ranker", String(60)),
    Column("words", Text),  # JSON list of [start, end, text]
    Column("charged", Integer, nullable=False, default=0),  # seconds taken from the balance
    Column("free", Boolean, nullable=False, default=False),  # the sample: not charged
    Column("error", String(500)),
    Column("attempts", Integer, nullable=False, default=0),
    Column("lease_until", DateTime),
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
    Index("ix_projects_user", "user_id", "created_at"),
    Index("ix_projects_status", "status", "lease_until"),
)

# status: draft -> queued -> working -> done | error (a done clip can be edited and rendered again)
clips = Table(
    "clips",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("project_id", String(32), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("rank", Integer, nullable=False),
    Column("start", Float, nullable=False),
    Column("end", Float, nullable=False),
    Column("suggested_start", Float, nullable=False),
    Column("suggested_end", Float, nullable=False),
    Column("score", Float, nullable=False, default=0.0),
    Column("reasons", Text),  # JSON
    Column("text", Text),
    Column("hook", String(200)),
    Column("show_hook", Boolean, nullable=False, default=True),
    Column("title", String(200)),
    Column("hashtags", String(300)),
    Column("layout", String(10), nullable=False, default="auto"),  # auto | track | center | fit
    Column("plan", Text),  # JSON from reframe
    Column("style", String(20), nullable=False, default="bold"),
    Column("edits", Text),  # JSON {chunk index: text}
    Column("status", String(12), nullable=False, default="draft"),
    Column("watermark", Boolean, nullable=False, default=True),
    Column("output_name", String(60)),
    Column("thumb_name", String(60)),
    Column("renders", Integer, nullable=False, default=0),
    Column("error", String(500)),
    Column("attempts", Integer, nullable=False, default=0),
    Column("lease_until", DateTime),
    Column("rendered_at", DateTime),
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
    Index("ix_clips_project", "project_id", "rank"),
    Index("ix_clips_status", "status", "lease_until"),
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

        # These events fire *before* the driver commits, so finish the transaction here and only then let the
        # next thread in (the driver's own commit/rollback that follows is then a no-op).
        @event.listens_for(engine, "commit")
        def _on_commit(conn):
            try:
                conn.connection.dbapi_connection.commit()
            finally:
                lock.release()

        @event.listens_for(engine, "rollback")
        def _on_rollback(conn):
            try:
                conn.connection.dbapi_connection.rollback()
            finally:
                lock.release()

        return engine
    return create_engine(url, pool_size=10, max_overflow=10, pool_pre_ping=True)


def init(engine: Engine) -> None:
    metadata.create_all(engine)


def is_postgres(engine_or_conn) -> bool:
    return engine_or_conn.dialect.name == "postgresql"
