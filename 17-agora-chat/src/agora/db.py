"""Tables. SQLite for one small server, Postgres for anything bigger."""

from __future__ import annotations

import threading

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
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
    # per-person overrides of the default limits (NULL: use the default)
    Column("daily_messages", Integer),
    Column("daily_tokens", Integer),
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

conversations = Table(
    "conversations",
    metadata,
    Column("id", String(32), primary_key=True),  # random, so ids can't be guessed
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("title", String(200), nullable=False),
    Column("model", String(200)),
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
    Index("ix_conv_user", "user_id", "updated_at"),
)

messages = Table(
    "messages",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("conversation_id", String(32), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
    Column("role", String(16), nullable=False),  # user | assistant
    Column("content", Text, nullable=False),
    Column("model", String(200)),  # the model that actually answered
    Column("status", String(16), nullable=False, default="done"),  # done | stopped | error
    Column("tokens_in", Integer, nullable=False, default=0),
    Column("tokens_out", Integer, nullable=False, default=0),
    Column("created_at", DateTime, nullable=False),
    Index("ix_msg_conv", "conversation_id", "id"),
)

attachments = Table(
    "attachments",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("message_id", Integer, ForeignKey("messages.id", ondelete="CASCADE")),
    Column("name", String(200), nullable=False),
    Column("kind", String(16), nullable=False),  # image | text
    Column("mime", String(100), nullable=False),
    Column("data", LargeBinary),  # images only
    Column("text", Text),  # extracted text for documents
    Column("size", Integer, nullable=False),
    Column("created_at", DateTime, nullable=False),
)

usage = Table(
    "usage",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("key", String(120), nullable=False),  # user:<id>:msg, user:<id>:tok, provider:<name>, ...
    Column("amount", Integer, nullable=False, default=1),
    Column("created_at", DateTime, nullable=False),
    Index("ix_usage_key", "key", "created_at"),
)


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        kwargs: dict = {"connect_args": {"check_same_thread": False, "timeout": 30}}
        if url in ("sqlite://", "sqlite:///:memory:"):
            kwargs["poolclass"] = StaticPool
        engine = create_engine(url, **kwargs)

        @event.listens_for(engine, "connect")
        def _on_connect(dbapi_conn, _record):
            dbapi_conn.isolation_level = None
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            if url not in ("sqlite://", "sqlite:///:memory:"):
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA synchronous=NORMAL")  # safe with WAL; one fsync per checkpoint, not per commit
            cur.close()

        # SQLite allows one writer. Threads that collide back off inside SQLite with sleeps of up to 100 ms,
        # which made answers start late under load; queueing them on a lock here is much faster.
        lock = threading.Lock()

        @event.listens_for(engine, "begin")
        def _on_begin(conn):
            lock.acquire()
            try:
                # Take the write lock at BEGIN, so "count, then record" in limits is never raced.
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
    return create_engine(url, pool_pre_ping=True, pool_size=10, max_overflow=10)


def init(engine: Engine) -> None:
    metadata.create_all(engine)


def is_postgres(conn) -> bool:
    return conn.dialect.name == "postgresql"
