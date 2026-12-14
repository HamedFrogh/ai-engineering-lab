"""Accounts, sessions, conversations, messages and attachments. Every read and write that takes an id also
takes the user id, so one person can never reach another person's chats or files."""

from __future__ import annotations

import re
from datetime import timedelta

from sqlalchemy import and_, delete, func, insert, or_, select, update
from sqlalchemy.engine import Engine

from . import clock, quota
from .config import Settings
from .context import Turn
from .db import attachments, conversations, init, make_engine, messages, sessions, usage, users
from .security import DUMMY_HASH, check_password, hash_password, new_id, new_token, same, sha256

SESSION_DAYS = 30
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]+\.[^@\s]{2,}$")
MAX_MESSAGE_CHARS = 30_000


class StoreError(Exception):
    """Something the person can fix; the message is shown to them."""


class NotFound(Exception):
    pass


class Store:
    def __init__(self, settings: Settings, engine: Engine | None = None):
        self.settings = settings
        self.engine = engine or make_engine(settings.database_url)
        init(self.engine)

    # ------------------------------------------------------------------ accounts
    def signup(self, email: str, password: str, invite: str = "", ip: str = "-") -> int:
        email = email.strip().lower()
        if not self.settings.open_signup:
            raise StoreError("Sign-up is closed on this site.")
        if self.settings.invite_code and not same(invite.strip(), self.settings.invite_code):
            raise StoreError("That invite code isn't right.")
        if not EMAIL_RE.match(email):
            raise StoreError("Enter a valid email address.")
        if len(password) < 10:
            raise StoreError("Use at least 10 characters for the password.")
        with self.engine.begin() as conn:
            try:
                quota.take(conn, f"signup:{ip}", [(self.settings.signups_per_ip_hour, timedelta(hours=1))], "signup")
            except quota.OverLimit as e:
                raise StoreError("Too many sign-ups from this network. Try again in an hour.") from e
            if conn.execute(select(users.c.id).where(users.c.email == email)).first():
                raise StoreError("There's already an account with this email. Sign in instead.")
            return conn.execute(
                insert(users).values(
                    email=email,
                    password_hash=hash_password(password),
                    is_admin=email in self.settings.admin_emails,
                    disabled=False,
                    created_at=clock.now(),
                )
            ).inserted_primary_key[0]

    def login(self, email: str, password: str, ip: str = "-") -> tuple[str, str]:
        email = email.strip().lower()
        with self.engine.begin() as conn:
            try:
                quota.take(conn, f"login:{email}", [(10, timedelta(minutes=15))], "login")
                quota.take(conn, f"loginip:{ip}", [(self.settings.logins_per_ip_15min, timedelta(minutes=15))], "login")
            except quota.OverLimit as e:
                raise StoreError("Too many tries. Wait 15 minutes and try again.") from e
        with self.engine.connect() as conn:
            row = conn.execute(select(users).where(users.c.email == email)).first()
        ok = check_password(password, row.password_hash if row else DUMMY_HASH)
        if not row or not ok:
            raise StoreError("Wrong email or password.")
        if row.disabled:
            raise StoreError("This account is switched off. Contact the site's admin.")
        token, csrf = new_token(), new_token()
        now = clock.now()
        with self.engine.begin() as conn:
            conn.execute(
                insert(sessions).values(
                    token_hash=sha256(token),
                    user_id=row.id,
                    csrf=csrf,
                    created_at=now,
                    expires_at=now + timedelta(days=SESSION_DAYS),
                )
            )
        return token, csrf

    def session(self, token: str | None):
        """(user row, csrf) for a live session, or None."""
        if not token:
            return None
        with self.engine.connect() as conn:
            row = conn.execute(
                select(users, sessions.c.csrf)
                .join(sessions, sessions.c.user_id == users.c.id)
                .where(sessions.c.token_hash == sha256(token), sessions.c.expires_at > clock.now())
            ).first()
        if not row or row.disabled:
            return None
        return row, row.csrf

    def logout(self, token: str | None) -> None:
        if token:
            with self.engine.begin() as conn:
                conn.execute(delete(sessions).where(sessions.c.token_hash == sha256(token)))

    def change_password(self, user_id: int, old: str, new: str) -> None:
        with self.engine.connect() as conn:
            row = conn.execute(select(users.c.password_hash).where(users.c.id == user_id)).first()
        if not row or not check_password(old, row.password_hash):
            raise StoreError("The current password isn't right.")
        if len(new) < 10:
            raise StoreError("Use at least 10 characters for the new password.")
        with self.engine.begin() as conn:
            conn.execute(update(users).where(users.c.id == user_id).values(password_hash=hash_password(new)))

    def delete_account(self, user_id: int) -> None:
        with self.engine.begin() as conn:
            conv_ids = select(conversations.c.id).where(conversations.c.user_id == user_id)
            conn.execute(delete(attachments).where(attachments.c.user_id == user_id))
            conn.execute(delete(messages).where(messages.c.conversation_id.in_(conv_ids)))
            conn.execute(delete(conversations).where(conversations.c.user_id == user_id))
            conn.execute(delete(sessions).where(sessions.c.user_id == user_id))
            conn.execute(delete(usage).where(usage.c.key.like(f"user:{user_id}:%")))
            conn.execute(delete(users).where(users.c.id == user_id))

    # ------------------------------------------------------------------ limits
    def user_limits(self, user) -> tuple[int, int]:
        lim = self.settings.limits
        return (user.daily_messages or lim.messages_per_day, user.daily_tokens or lim.tokens_per_day)

    def take_message(self, user, estimated_tokens: int) -> None:
        """Count one message against the person's limits, or raise OverLimit."""
        lim = self.settings.limits
        per_day, tokens_day = self.user_limits(user)
        with self.engine.begin() as conn:
            if quota.used(conn, f"user:{user.id}:tok", quota.DAY) + estimated_tokens > tokens_day:
                raise quota.OverLimit("tokens", quota.retry_after(conn, f"user:{user.id}:tok", quota.DAY))
            quota.take(
                conn,
                f"user:{user.id}:msg",
                [(lim.messages_per_minute, quota.MINUTE), (per_day, quota.DAY)],
                "messages",
            )

    def take_provider(self, provider: str) -> None:
        cap = self.settings.caps[provider]
        with self.engine.begin() as conn:
            quota.take(
                conn, f"provider:{provider}", [(cap.per_minute, quota.MINUTE), (cap.per_day, quota.DAY)], provider
            )

    def usage_summary(self, user) -> dict:
        per_day, tokens_day = self.user_limits(user)
        with self.engine.connect() as conn:
            return {
                "messages_today": quota.used(conn, f"user:{user.id}:msg", quota.DAY),
                "messages_limit": per_day,
                "tokens_today": quota.used(conn, f"user:{user.id}:tok", quota.DAY),
                "tokens_limit": tokens_day,
            }

    def provider_usage(self) -> dict:
        with self.engine.connect() as conn:
            return {
                name: {
                    "minute": quota.used(conn, f"provider:{name}", quota.MINUTE),
                    "day": quota.used(conn, f"provider:{name}", quota.DAY),
                    "per_minute": cap.per_minute,
                    "per_day": cap.per_day,
                }
                for name, cap in self.settings.caps.items()
            }

    # ------------------------------------------------------------------ conversations
    def conversations(self, user_id: int, q: str = "", limit: int = 200) -> list[dict]:
        with self.engine.connect() as conn:
            stmt = select(conversations.c.id, conversations.c.title, conversations.c.updated_at).where(
                conversations.c.user_id == user_id
            )
            if q.strip():
                pattern = f"%{q.strip().lower()}%"
                in_messages = select(messages.c.conversation_id).where(func.lower(messages.c.content).like(pattern))
                stmt = stmt.where(
                    or_(func.lower(conversations.c.title).like(pattern), conversations.c.id.in_(in_messages))
                )
            rows = conn.execute(stmt.order_by(conversations.c.updated_at.desc()).limit(limit)).all()
        return [{"id": r.id, "title": r.title, "updated_at": r.updated_at.isoformat()} for r in rows]

    def _owned(self, conn, user_id: int, conv_id: str):
        row = conn.execute(
            select(conversations).where(conversations.c.id == conv_id, conversations.c.user_id == user_id)
        ).first()
        if not row:
            raise NotFound()
        return row

    def create_conversation(self, user_id: int, title: str, model: str | None) -> str:
        cid = new_id()
        now = clock.now()
        with self.engine.begin() as conn:
            conn.execute(
                insert(conversations).values(
                    id=cid,
                    user_id=user_id,
                    title=title[:200] or "New chat",
                    model=model,
                    created_at=now,
                    updated_at=now,
                )
            )
        return cid

    def conversation(self, user_id: int, conv_id: str) -> dict:
        with self.engine.connect() as conn:
            conv = self._owned(conn, user_id, conv_id)
            rows = conn.execute(
                select(messages).where(messages.c.conversation_id == conv_id).order_by(messages.c.id)
            ).all()
            files = conn.execute(
                select(attachments.c.id, attachments.c.message_id, attachments.c.name, attachments.c.kind).where(
                    attachments.c.message_id.in_([r.id for r in rows] or [-1])
                )
            ).all()
        by_msg: dict[int, list[dict]] = {}
        for f in files:
            by_msg.setdefault(f.message_id, []).append({"id": f.id, "name": f.name, "kind": f.kind})
        return {
            "id": conv.id,
            "title": conv.title,
            "model": conv.model,
            "messages": [
                {
                    "id": r.id,
                    "role": r.role,
                    "content": r.content,
                    "model": r.model,
                    "status": r.status,
                    "files": by_msg.get(r.id, []),
                }
                for r in rows
            ],
        }

    def rename(self, user_id: int, conv_id: str, title: str) -> None:
        title = " ".join(title.split())[:200]
        if not title:
            raise StoreError("The title can't be empty.")
        with self.engine.begin() as conn:
            self._owned(conn, user_id, conv_id)
            conn.execute(update(conversations).where(conversations.c.id == conv_id).values(title=title))

    def delete_conversation(self, user_id: int, conv_id: str) -> None:
        with self.engine.begin() as conn:
            self._owned(conn, user_id, conv_id)
            ids = select(messages.c.id).where(messages.c.conversation_id == conv_id)
            conn.execute(delete(attachments).where(attachments.c.message_id.in_(ids)))
            conn.execute(delete(messages).where(messages.c.conversation_id == conv_id))
            conn.execute(delete(conversations).where(conversations.c.id == conv_id))

    def export_markdown(self, user_id: int, conv_id: str) -> tuple[str, str]:
        conv = self.conversation(user_id, conv_id)
        lines = [f"# {conv['title']}", ""]
        for m in conv["messages"]:
            who = "You" if m["role"] == "user" else f"Assistant ({m['model'] or 'unknown model'})"
            lines += [f"## {who}", "", m["content"], ""]
            lines += [f"_Attached: {f['name']}_" for f in m["files"]]
        return conv["title"], "\n".join(lines).rstrip() + "\n"

    # ------------------------------------------------------------------ attachments
    def add_attachment(self, user, name: str, kind: str, mime: str, data: bytes | None, text: str | None) -> str:
        aid = new_id()
        size = len(data) if data is not None else len((text or "").encode())
        with self.engine.begin() as conn:
            quota.take(conn, f"user:{user.id}:upload", [(self.settings.limits.uploads_per_day, quota.DAY)], "uploads")
            conn.execute(
                insert(attachments).values(
                    id=aid,
                    user_id=user.id,
                    message_id=None,
                    name=name[:200] or "file",
                    kind=kind,
                    mime=mime,
                    data=data,
                    text=text,
                    size=size,
                    created_at=clock.now(),
                )
            )
        return aid

    def attachment(self, user_id: int, aid: str):
        with self.engine.connect() as conn:
            row = conn.execute(
                select(attachments).where(attachments.c.id == aid, attachments.c.user_id == user_id)
            ).first()
        if not row:
            raise NotFound()
        return row

    def pending_attachments(self, user_id: int, ids: list[str]) -> list:
        """The person's own uploads that aren't part of a message yet, in the order given."""
        if not ids:
            return []
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(attachments).where(
                    attachments.c.id.in_(ids), attachments.c.user_id == user_id, attachments.c.message_id.is_(None)
                )
            ).all()
        found = {r.id: r for r in rows}
        if len(found) != len(set(ids)):
            raise StoreError("One of the attached files is gone. Attach it again.")
        return [found[i] for i in ids]

    # ------------------------------------------------------------------ messages
    def add_user_message(self, user_id: int, conv_id: str, text: str, attachment_ids: list[str]) -> int:
        now = clock.now()
        with self.engine.begin() as conn:
            self._owned(conn, user_id, conv_id)
            mid = conn.execute(
                insert(messages).values(
                    conversation_id=conv_id, role="user", content=text, status="done", created_at=now
                )
            ).inserted_primary_key[0]
            if attachment_ids:
                res = conn.execute(
                    update(attachments)
                    .where(
                        attachments.c.id.in_(attachment_ids),
                        attachments.c.user_id == user_id,
                        attachments.c.message_id.is_(None),
                    )
                    .values(message_id=mid)
                )
                if res.rowcount != len(set(attachment_ids)):
                    raise StoreError("One of the attached files is gone. Attach it again.")
            conn.execute(update(conversations).where(conversations.c.id == conv_id).values(updated_at=now))
        return mid

    def drop_last_answer(self, user_id: int, conv_id: str) -> None:
        """For "regenerate": remove the last answer so a new one takes its place."""
        with self.engine.begin() as conn:
            self._owned(conn, user_id, conv_id)
            last = conn.execute(
                select(messages.c.id, messages.c.role)
                .where(messages.c.conversation_id == conv_id)
                .order_by(messages.c.id.desc())
                .limit(1)
            ).first()
            if not last or last.role != "assistant":
                raise StoreError("There's no answer to try again.")
            conn.execute(delete(messages).where(messages.c.id == last.id))

    def edit_last_question(self, user_id: int, conv_id: str, text: str) -> None:
        """Change the last question and drop the answer after it."""
        with self.engine.begin() as conn:
            self._owned(conn, user_id, conv_id)
            rows = conn.execute(
                select(messages.c.id, messages.c.role)
                .where(messages.c.conversation_id == conv_id)
                .order_by(messages.c.id.desc())
                .limit(2)
            ).all()
            q = next((r for r in rows if r.role == "user"), None)
            if not q:
                raise StoreError("There's no question to edit.")
            later = [r.id for r in rows if r.id > q.id]
            if later:
                conn.execute(delete(messages).where(messages.c.id.in_(later)))
            conn.execute(update(messages).where(messages.c.id == q.id).values(content=text))

    def turns(self, user_id: int, conv_id: str) -> list[Turn]:
        with self.engine.connect() as conn:
            self._owned(conn, user_id, conv_id)
            rows = conn.execute(
                select(messages.c.id, messages.c.role, messages.c.content, messages.c.status)
                .where(messages.c.conversation_id == conv_id)
                .order_by(messages.c.id)
            ).all()
            files = conn.execute(
                select(attachments).where(attachments.c.message_id.in_([r.id for r in rows] or [-1]))
            ).all()
        by_msg: dict[int, list] = {}
        for f in files:
            by_msg.setdefault(f.message_id, []).append(f)
        out = []
        for r in rows:
            if r.role == "assistant" and r.status == "error" and not r.content.strip():
                continue
            fs = by_msg.get(r.id, [])
            out.append(
                Turn(
                    r.role,
                    r.content,
                    files=[(f.name, f.text or "") for f in fs if f.kind == "text"],
                    images=[(f.mime, f.data) for f in fs if f.kind == "image"],
                )
            )
        return out

    def last_user_message(self, user_id: int, conv_id: str) -> str:
        with self.engine.connect() as conn:
            self._owned(conn, user_id, conv_id)
            row = conn.execute(
                select(messages.c.content)
                .where(messages.c.conversation_id == conv_id, messages.c.role == "user")
                .order_by(messages.c.id.desc())
                .limit(1)
            ).first()
        return row.content if row else ""

    def save_answer(
        self, user_id: int, conv_id: str, text: str, model: str | None, status: str, tokens_in: int, tokens_out: int
    ) -> int | None:
        """Store the answer and count its tokens. Runs even when the person closed the page mid-answer."""
        now = clock.now()
        with self.engine.begin() as conn:
            quota.add(conn, f"user:{user_id}:tok", tokens_in + tokens_out)
            exists = conn.execute(
                select(conversations.c.id).where(conversations.c.id == conv_id, conversations.c.user_id == user_id)
            ).first()
            if not exists:  # deleted while the answer was streaming
                return None
            mid = conn.execute(
                insert(messages).values(
                    conversation_id=conv_id,
                    role="assistant",
                    content=text,
                    model=model,
                    status=status,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    created_at=now,
                )
            ).inserted_primary_key[0]
            conn.execute(update(conversations).where(conversations.c.id == conv_id).values(updated_at=now, model=model))
        return mid

    # ------------------------------------------------------------------ admin
    def admin_users(self, q: str = "") -> list:
        with self.engine.connect() as conn:
            stmt = select(users.c.id, users.c.email, users.c.is_admin, users.c.disabled, users.c.created_at)
            if q:
                stmt = stmt.where(users.c.email.like(f"%{q.lower()}%"))
            rows = conn.execute(stmt.order_by(users.c.id.desc()).limit(200)).all()
            out = []
            for r in rows:
                out.append(
                    {
                        "id": r.id,
                        "email": r.email,
                        "is_admin": r.is_admin,
                        "disabled": r.disabled,
                        "messages_today": quota.used(conn, f"user:{r.id}:msg", quota.DAY),
                        "tokens_today": quota.used(conn, f"user:{r.id}:tok", quota.DAY),
                    }
                )
        return out

    def set_user(self, user_id: int, disabled: bool | None = None, daily_messages: int | None = None) -> None:
        values: dict = {}
        if disabled is not None:
            values["disabled"] = disabled
        if daily_messages is not None:
            values["daily_messages"] = daily_messages or None
        with self.engine.begin() as conn:
            conn.execute(update(users).where(users.c.id == user_id).values(**values))
            if disabled:
                conn.execute(delete(sessions).where(sessions.c.user_id == user_id))

    def stats(self) -> dict:
        with self.engine.connect() as conn:
            day = clock.now() - timedelta(days=1)
            return {
                "users": conn.execute(select(func.count()).select_from(users)).scalar_one(),
                "conversations": conn.execute(select(func.count()).select_from(conversations)).scalar_one(),
                "messages_24h": conn.execute(
                    select(func.count()).select_from(messages).where(messages.c.created_at > day)
                ).scalar_one(),
            }

    def maintenance(self) -> dict:
        now = clock.now()
        with self.engine.begin() as conn:
            done = {
                "usage": quota.purge(conn),
                "sessions": conn.execute(delete(sessions).where(sessions.c.expires_at < now)).rowcount,
                "unused_uploads": conn.execute(
                    delete(attachments).where(
                        and_(attachments.c.message_id.is_(None), attachments.c.created_at < now - timedelta(days=1))
                    )
                ).rowcount,
            }
        return done
