"""Tables (SQLAlchemy Core) that run the same on SQLite and Postgres."""

from __future__ import annotations

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
)
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool
from sqlalchemy.sql.schema import Table

metadata = MetaData()

users = Table(
    "users",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("email", String(254), nullable=False, unique=True),
    Column("password_hash", String(200), nullable=False),
    Column("university_id", String(40), nullable=False),
    Column("birth_date", Date, nullable=False),
    Column("created_at", DateTime, nullable=False),
    Column("email_verified_at", DateTime),
    # Set when every check the university needs has passed; the account is "verified" while this is in the future.
    Column("verified_until", DateTime),
    Column("status", String(12), nullable=False, default="active"),  # active | banned
    Column("ban_reason", String(200)),
    Column("hidden", Boolean, nullable=False, default=False),  # hidden by reports, pending review
    Column("no_dating", Boolean, nullable=False, default=False),  # admin closed dating (e.g. age doubt)
    Column("dating_confirmed_at", DateTime),  # user confirmed 18+ and the dating rules
)

email_codes = Table(
    "email_codes",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("purpose", String(10), nullable=False),  # verify | reset
    Column("code_hash", String(64), nullable=False),
    Column("expires_at", DateTime, nullable=False),
    Column("attempts", Integer, nullable=False, default=0),
    Column("used_at", DateTime),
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

id_checks = Table(
    "id_checks",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("photo", LargeBinary),  # encrypted; set to NULL as soon as it is reviewed
    Column("mime", String(20)),
    Column("submitted_at", DateTime, nullable=False),
    Column("status", String(10), nullable=False, default="pending"),  # pending | approved | rejected | expired
    Column("reviewed_at", DateTime),
    Column("reviewer_id", Integer),
    Column("reason", String(200)),
)

profiles = Table(
    "profiles",
    metadata,
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
    Column("display_name", String(40), nullable=False),
    Column("year_of_study", Integer),
    Column("program", String(80)),
    Column("bio", String(500)),
    Column("interests", String(400)),  # comma separated, lower case
    Column("courses", String(400)),
    Column("languages", String(200)),
    Column("friends_on", Boolean, nullable=False, default=False),
    Column("study_on", Boolean, nullable=False, default=False),
    Column("dating_on", Boolean, nullable=False, default=False),
    Column("gender", String(12)),  # dating only: woman | man | nonbinary
    Column("interested_in", String(40)),  # dating only, comma separated
    Column("dating_bio", String(300)),
    Column("updated_at", DateTime, nullable=False),
)

swipes = Table(
    "swipes",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("target_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("mode", String(8), nullable=False),
    Column("action", String(5), nullable=False),  # like | pass
    Column("created_at", DateTime, nullable=False),
    UniqueConstraint("user_id", "target_id", "mode", name="uq_swipe"),
)
Index("ix_swipes_target", swipes.c.target_id, swipes.c.mode)

matches = Table(
    "matches",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("user_a", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),  # always the smaller id
    Column("user_b", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("mode", String(8), nullable=False),
    Column("created_at", DateTime, nullable=False),
    Column("ended_at", DateTime),
    UniqueConstraint("user_a", "user_b", "mode", name="uq_match"),
)

messages = Table(
    "messages",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("match_id", Integer, ForeignKey("matches.id", ondelete="CASCADE"), nullable=False),
    Column("sender_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("body", Text, nullable=False),
    Column("created_at", DateTime, nullable=False),
)
Index("ix_messages_match", messages.c.match_id, messages.c.id)

blocks = Table(
    "blocks",
    metadata,
    Column("blocker_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
    Column("blocked_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
    Column("created_at", DateTime, nullable=False),
)

reports = Table(
    "reports",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("reporter_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("target_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("match_id", Integer),
    Column("reason", String(30), nullable=False),
    Column("details", String(1000)),
    Column("created_at", DateTime, nullable=False),
    Column("status", String(10), nullable=False, default="open"),  # open | dismissed | actioned
    Column("resolved_by", Integer),
    Column("resolved_at", DateTime),
)

rate_events = Table(
    "rate_events",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("key", String(120), nullable=False),
    Column("created_at", DateTime, nullable=False),
)
Index("ix_rate_key_time", rate_events.c.key, rate_events.c.created_at)

admin_actions = Table(
    "admin_actions",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("admin_id", Integer, nullable=False),
    Column("action", String(30), nullable=False),
    Column("target_user_id", Integer),
    Column("note", String(300)),
    Column("created_at", DateTime, nullable=False),
)


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        kwargs: dict = {"connect_args": {"check_same_thread": False, "timeout": 30}}
        if url in ("sqlite://", "sqlite:///:memory:"):
            kwargs["poolclass"] = StaticPool
        engine = create_engine(url, **kwargs)

        @event.listens_for(engine, "connect")
        def _on_connect(dbapi_conn, _record):
            # Let SQLAlchemy's "begin" event below decide when transactions start.
            dbapi_conn.isolation_level = None
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            if url not in ("sqlite://", "sqlite:///:memory:"):
                cur.execute("PRAGMA journal_mode=WAL")
            cur.close()

        @event.listens_for(engine, "begin")
        def _on_begin(conn):
            # Every transaction takes the write lock up front, so check-then-write is never raced.
            conn.exec_driver_sql("BEGIN IMMEDIATE")

        return engine
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5)


def init(engine: Engine) -> None:
    metadata.create_all(engine)


def is_postgres(engine_or_conn) -> bool:
    return engine_or_conn.dialect.name == "postgresql"
