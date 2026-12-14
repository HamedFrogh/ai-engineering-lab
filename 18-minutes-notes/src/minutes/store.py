"""Accounts, notes, recordings, transcripts and the job queue. Every read and write that takes a note id also
takes the user id, so one person can never reach another person's notes."""

from __future__ import annotations

import json
import math
import re
import shutil
from datetime import timedelta
from pathlib import Path

from sqlalchemy import and_, delete, exists, func, insert, or_, select, update
from sqlalchemy.engine import Engine

from . import clock, quota
from .config import Settings
from .db import init, is_postgres, make_engine, notes, segments, sessions, usage, users
from .security import DUMMY_HASH, check_password, hash_password, new_id, new_token, same, sha256
from .transcribe.base import Segment

SESSION_DAYS = 30
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]+\.[^@\s]{2,}$")
MAX_CHUNK_BYTES = 8 * 1024 * 1024


class StoreError(Exception):
    """Something the person can fix; the message is shown to them."""


class NotFound(Exception):
    pass


class OutOfOrder(Exception):
    def __init__(self, expected: int):
        super().__init__(f"expected chunk {expected}")
        self.expected = expected


class Store:
    def __init__(self, settings: Settings, engine: Engine | None = None):
        self.settings = settings
        self.engine = engine or make_engine(settings.database_url)
        init(self.engine)
        settings.data_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ files
    def folder(self, note_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{24}", note_id):
            raise NotFound
        return self.settings.data_dir / note_id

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
        with self.engine.connect() as conn:
            ids = [r.id for r in conn.execute(select(notes.c.id).where(notes.c.user_id == user_id))]
        with self.engine.begin() as conn:
            conn.execute(delete(segments).where(segments.c.note_id.in_(ids)))
            conn.execute(delete(notes).where(notes.c.user_id == user_id))
            conn.execute(delete(sessions).where(sessions.c.user_id == user_id))
            conn.execute(delete(usage).where(usage.c.key.like(f"user:{user_id}:%")))
            conn.execute(delete(users).where(users.c.id == user_id))
        for nid in ids:
            shutil.rmtree(self.folder(nid), ignore_errors=True)

    # ------------------------------------------------------------------ limits
    def daily_minutes(self, user) -> int:
        return user.daily_minutes or self.settings.limits.audio_minutes_per_day

    def usage_summary(self, user) -> dict:
        with self.engine.connect() as conn:
            return {
                "notes_today": quota.used(conn, f"user:{user.id}:notes", quota.DAY),
                "notes_per_day": self.settings.limits.notes_per_day,
                "minutes_today": quota.used(conn, f"user:{user.id}:min", quota.DAY),
                "minutes_per_day": self.daily_minutes(user),
                "max_minutes_per_note": self.settings.limits.max_minutes_per_note,
            }

    def take_provider(self, provider: str) -> None:
        cap = self.settings.caps[provider]
        with self.engine.begin() as conn:
            quota.take(
                conn, f"provider:{provider}", [(cap.per_minute, quota.MINUTE), (cap.per_day, quota.DAY)], provider
            )

    # ------------------------------------------------------------------ notes
    def create_note(
        self,
        user,
        source: str,
        consent: bool,
        language: str | None,
        title: str = "",
        keep_audio: bool | None = None,
    ) -> str:
        """Start a recording or an upload. Nothing is created unless the person confirmed consent."""
        if not consent:
            raise StoreError("Confirm that everyone being recorded knows and agrees before you start.")
        if source not in ("record", "upload"):
            raise StoreError("Unknown source.")
        language = (language or "").strip().lower()[:10] or None
        if language and not re.fullmatch(r"[a-z]{2,3}", language):
            language = None
        lim = self.settings.limits
        now = clock.now()
        nid = new_id()
        with self.engine.begin() as conn:
            quota.take(conn, f"user:{user.id}:notes", [(lim.notes_per_day, quota.DAY)], "notes")
            if quota.used(conn, f"user:{user.id}:min", quota.DAY) >= self.daily_minutes(user):
                raise quota.OverLimit("minutes", quota.retry_after(conn, f"user:{user.id}:min", quota.DAY))
            conn.execute(
                insert(notes).values(
                    id=nid,
                    user_id=user.id,
                    title=(title.strip()[:200] or now.strftime("Recording %d %b %Y, %H:%M")),
                    source=source,
                    status="recording" if source == "record" else "uploading",
                    progress=0.0,
                    consent_at=now,
                    language=language,
                    keep_audio=self.settings.keep_audio if keep_audio is None else bool(keep_audio),
                    next_seq=0,
                    audio_bytes=0,
                    attempts=0,
                    created_at=now,
                    updated_at=now,
                )
            )
        self.folder(nid).mkdir(parents=True, exist_ok=True)
        return nid

    def _owned(self, conn, user_id: int, note_id: str):
        row = conn.execute(select(notes).where(notes.c.id == note_id, notes.c.user_id == user_id)).first()
        if not row:
            raise NotFound
        return row

    def append_chunk(self, user_id: int, note_id: str, seq: int, data: bytes) -> int:
        """Add the next piece of a live recording. Safe to resend: a chunk already stored is ignored.
        Returns the next chunk number the server expects."""
        if len(data) > MAX_CHUNK_BYTES:
            raise StoreError("That piece of the recording is too big.")
        max_bytes = self.settings.limits.max_upload_mb * 1024 * 1024
        with self.engine.begin() as conn:
            row = self._owned(conn, user_id, note_id)
            if row.status != "recording":
                raise StoreError("This recording has already finished.")
            if seq < row.next_seq:
                return row.next_seq  # a retry of a chunk that already arrived
            if seq > row.next_seq:
                raise OutOfOrder(row.next_seq)
            if row.audio_bytes + len(data) > max_bytes:
                raise StoreError("The recording is too long. Stop and start a new one.")
            path = self.folder(note_id) / "source"
            with open(path, "r+b" if path.exists() else "wb") as f:
                # write at the stored length, so a piece whose database update failed is overwritten on resend
                f.seek(row.audio_bytes)
                f.truncate()
                f.write(data)
            conn.execute(
                update(notes)
                .where(notes.c.id == note_id)
                .values(next_seq=seq + 1, audio_bytes=row.audio_bytes + len(data), updated_at=clock.now())
            )
            return seq + 1

    def save_upload(self, user_id: int, note_id: str, src: Path, size: int) -> None:
        with self.engine.begin() as conn:
            row = self._owned(conn, user_id, note_id)
            if row.status != "uploading":
                raise StoreError("This note already has its audio.")
            shutil.move(str(src), self.folder(note_id) / "source")
            conn.execute(
                update(notes)
                .where(notes.c.id == note_id)
                .values(status="queued", audio_bytes=size, stage="Waiting to start", updated_at=clock.now())
            )

    def finish_recording(self, user_id: int | None, note_id: str) -> None:
        """Queue a recording for transcription (the person pressed Stop, or it went quiet for too long)."""
        with self.engine.begin() as conn:
            stmt = select(notes).where(notes.c.id == note_id)
            if user_id is not None:
                stmt = stmt.where(notes.c.user_id == user_id)
            row = conn.execute(stmt).first()
            if not row:
                raise NotFound
            if row.status != "recording":
                return  # pressing Stop twice is fine
            empty = row.audio_bytes == 0
            if empty:
                conn.execute(delete(notes).where(notes.c.id == note_id))
            else:
                conn.execute(
                    update(notes)
                    .where(notes.c.id == note_id)
                    .values(status="queued", stage="Waiting to start", updated_at=clock.now())
                )
        if empty:  # raised after the commit, so the delete sticks
            shutil.rmtree(self.folder(note_id), ignore_errors=True)
            raise StoreError("Nothing was recorded.")

    def notes(self, user_id: int, q: str = "", limit: int = 200) -> list[dict]:
        with self.engine.connect() as conn:
            stmt = select(
                notes.c.id,
                notes.c.title,
                notes.c.status,
                notes.c.stage,
                notes.c.progress,
                notes.c.duration,
                notes.c.created_at,
                notes.c.source,
            ).where(notes.c.user_id == user_id)
            q = q.strip()
            if q:
                needle = q.lower()
                stmt = stmt.where(
                    or_(
                        func.lower(notes.c.title).contains(needle, autoescape=True),
                        exists().where(
                            segments.c.note_id == notes.c.id,
                            func.lower(segments.c.text).contains(needle, autoescape=True),
                        ),
                    )
                )
            rows = conn.execute(stmt.order_by(notes.c.created_at.desc()).limit(limit)).all()
            out = []
            for r in rows:
                item = {
                    "id": r.id,
                    "title": r.title,
                    "status": r.status,
                    "stage": r.stage,
                    "progress": r.progress,
                    "duration": r.duration,
                    "created_at": r.created_at.isoformat(),
                    "source": r.source,
                }
                if q:
                    hit = conn.execute(
                        select(segments.c.start, segments.c.text)
                        .where(
                            segments.c.note_id == r.id,
                            func.lower(segments.c.text).contains(q.lower(), autoescape=True),
                        )
                        .order_by(segments.c.idx)
                        .limit(1)
                    ).first()
                    if hit:
                        item["match"] = {"at": hit.start, "text": hit.text[:200]}
                out.append(item)
            return out

    def note(self, user_id: int, note_id: str) -> dict:
        with self.engine.connect() as conn:
            r = self._owned(conn, user_id, note_id)
            segs = conn.execute(
                select(segments.c.start, segments.c.end, segments.c.text)
                .where(segments.c.note_id == note_id)
                .order_by(segments.c.idx)
            ).all()
        has_audio = bool(r.audio_name) and (self.folder(note_id) / r.audio_name).exists()
        return {
            "id": r.id,
            "title": r.title,
            "status": r.status,
            "stage": r.stage,
            "progress": r.progress,
            "source": r.source,
            "language": r.language,
            "duration": r.duration,
            "created_at": r.created_at.isoformat(),
            "consent_at": r.consent_at.isoformat(),
            "error": r.error,
            "transcriber": r.transcriber,
            "summarizer": r.summarizer,
            "keep_audio": r.keep_audio,
            "has_audio": has_audio,
            "summary": json.loads(r.summary) if r.summary else None,
            "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in segs],
        }

    def rename(self, user_id: int, note_id: str, title: str) -> None:
        title = " ".join(title.split())[:200]
        if not title:
            raise StoreError("The title can't be empty.")
        with self.engine.begin() as conn:
            self._owned(conn, user_id, note_id)
            conn.execute(update(notes).where(notes.c.id == note_id).values(title=title, updated_at=clock.now()))

    def set_keep_audio(self, user_id: int, note_id: str, keep: bool) -> None:
        with self.engine.begin() as conn:
            row = self._owned(conn, user_id, note_id)
            conn.execute(update(notes).where(notes.c.id == note_id).values(keep_audio=keep))
        if not keep and row.status in ("done", "error") and row.audio_name:
            self.drop_audio(note_id)

    def delete_note(self, user_id: int, note_id: str) -> None:
        with self.engine.begin() as conn:
            self._owned(conn, user_id, note_id)
            conn.execute(delete(segments).where(segments.c.note_id == note_id))
            conn.execute(delete(notes).where(notes.c.id == note_id))
        shutil.rmtree(self.folder(note_id), ignore_errors=True)

    def audio_path(self, user_id: int, note_id: str) -> Path:
        with self.engine.connect() as conn:
            row = self._owned(conn, user_id, note_id)
        if not row.audio_name:
            raise NotFound
        path = self.folder(note_id) / row.audio_name
        if not path.exists():
            raise NotFound
        return path

    def retry(self, user_id: int, note_id: str, summary_only: bool = False) -> None:
        """Run a failed note again, or write the summary of a finished one again. A note whose transcript was
        saved keeps it and only the summary is redone, so a retry never costs transcription minutes twice."""
        folder = self.folder(note_id)
        with self.engine.begin() as conn:
            row = self._owned(conn, user_id, note_id)
            if row.status not in ("done", "error"):
                raise StoreError("This note is still being worked on.")
            has_transcript = conn.execute(select(segments.c.id).where(segments.c.note_id == note_id).limit(1)).first()
            if row.status == "done" and not summary_only:
                raise StoreError("This note is already done.")
            if summary_only and not has_transcript:
                raise StoreError("There's no transcript to summarise yet.")
            has_audio = (folder / "source").exists() or (row.audio_name and (folder / row.audio_name).exists())
            if not has_transcript and not has_audio:
                raise StoreError("The audio for this note is gone, so it can't be transcribed again.")
            conn.execute(
                update(notes)
                .where(notes.c.id == note_id)
                .values(
                    status="queued",
                    stage="Waiting to start",
                    progress=0.0,
                    error=None,
                    attempts=0,
                    lease_until=None,
                    updated_at=clock.now(),
                )
            )

    # ------------------------------------------------------------------ worker side
    def claim(self) -> dict | None:
        """Take the next job: a queued note, or one whose worker stopped renewing its lease (it died)."""
        now = clock.now()
        with self.engine.begin() as conn:
            stmt = (
                select(notes)
                .where(
                    or_(
                        and_(notes.c.status == "queued", or_(notes.c.lease_until.is_(None), notes.c.lease_until < now)),
                        and_(notes.c.status == "working", notes.c.lease_until < now),
                    )
                )
                .order_by(notes.c.updated_at)
                .limit(1)
            )
            if is_postgres(conn):
                stmt = stmt.with_for_update(skip_locked=True)
            row = conn.execute(stmt).first()
            if not row:
                return None
            if row.attempts >= self.settings.job_attempts:
                conn.execute(
                    update(notes)
                    .where(notes.c.id == row.id)
                    .values(
                        status="error",
                        lease_until=None,
                        stage=None,
                        error=row.error or "Processing stopped several times. Try again.",
                        updated_at=now,
                    )
                )
                return None
            conn.execute(
                update(notes)
                .where(notes.c.id == row.id)
                .values(
                    status="working",
                    attempts=row.attempts + 1,
                    lease_until=now + timedelta(seconds=self.settings.lease_seconds),
                    updated_at=now,
                )
            )
            has_transcript = (
                conn.execute(select(segments.c.id).where(segments.c.note_id == row.id).limit(1)).first() is not None
            )
            return {
                "id": row.id,
                "user_id": row.user_id,
                "language": row.language,
                "duration": row.duration,
                "audio_name": row.audio_name,
                "attempt": row.attempts + 1,
                "has_transcript": has_transcript,
                "summary": row.summary,
            }

    def heartbeat(self, note_id: str, stage: str, progress: float) -> None:
        """Renew the lease and show progress. Raises NotFound if the note was deleted meanwhile."""
        now = clock.now()
        with self.engine.begin() as conn:
            n = conn.execute(
                update(notes)
                .where(notes.c.id == note_id, notes.c.status == "working")
                .values(
                    stage=stage,
                    progress=round(progress, 3),
                    lease_until=now + timedelta(seconds=self.settings.lease_seconds),
                    updated_at=now,
                )
            ).rowcount
        if not n:
            raise NotFound

    def set_audio(self, note_id: str, audio_name: str, duration: float) -> None:
        """Record the converted audio and count its minutes against the person's daily share, once."""
        with self.engine.begin() as conn:
            row = conn.execute(select(notes).where(notes.c.id == note_id)).first()
            if not row:
                raise NotFound
            if row.duration is None:
                user = conn.execute(select(users).where(users.c.id == row.user_id)).first()
                minutes = max(1, math.ceil(duration / 60))
                quota.take(conn, f"user:{row.user_id}:min", [(self.daily_minutes(user), quota.DAY)], "minutes", minutes)
            conn.execute(update(notes).where(notes.c.id == note_id).values(audio_name=audio_name, duration=duration))

    def save_transcript(self, note_id: str, segs: list[Segment], language: str | None, transcriber: str) -> None:
        """Replace the transcript in one go, so a retried job never leaves half of one or a duplicate."""
        with self.engine.begin() as conn:
            if not conn.execute(select(notes.c.id).where(notes.c.id == note_id)).first():
                raise NotFound
            conn.execute(delete(segments).where(segments.c.note_id == note_id))
            if segs:
                conn.execute(
                    insert(segments),
                    [
                        {"note_id": note_id, "idx": i, "start": s.start, "end": s.end, "text": s.text}
                        for i, s in enumerate(segs)
                    ],
                )
            values: dict = {"transcriber": transcriber, "updated_at": clock.now()}
            if language:
                values["language"] = language[:10]
            conn.execute(update(notes).where(notes.c.id == note_id).values(**values))

    def transcript(self, note_id: str) -> list[Segment]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(segments.c.start, segments.c.end, segments.c.text)
                .where(segments.c.note_id == note_id)
                .order_by(segments.c.idx)
            ).all()
        return [Segment(r.start, r.end, r.text) for r in rows]

    def finish(self, note_id: str, summary: dict, summarizer: str, title: str | None) -> None:
        with self.engine.begin() as conn:
            row = conn.execute(select(notes).where(notes.c.id == note_id)).first()
            if not row:
                raise NotFound
            values = {
                "status": "done",
                "stage": None,
                "progress": 1.0,
                "summary": json.dumps(summary, ensure_ascii=False),
                "summarizer": summarizer,
                "lease_until": None,
                "error": None,
                "updated_at": clock.now(),
            }
            if title and row.title.startswith("Recording ") and row.source == "record":
                values["title"] = title[:200]
            conn.execute(update(notes).where(notes.c.id == note_id).values(**values))
            keep = row.keep_audio
        self.cleanup(note_id, keep_audio=keep)

    def fail(self, note_id: str, message: str, retry: bool) -> None:
        """Record a failure. Retryable ones wait a little and go back in the queue until attempts run out."""
        now = clock.now()
        with self.engine.begin() as conn:
            row = conn.execute(select(notes).where(notes.c.id == note_id)).first()
            if not row:
                return
            if retry and row.attempts < self.settings.job_attempts:
                wait = 30 * row.attempts
                conn.execute(
                    update(notes)
                    .where(notes.c.id == note_id)
                    .values(
                        status="queued",
                        stage="Waiting to try again",
                        error=message[:500],
                        lease_until=now + timedelta(seconds=wait),
                        updated_at=now,
                    )
                )
                return
            conn.execute(
                update(notes)
                .where(notes.c.id == note_id)
                .values(status="error", stage=None, error=message[:500], lease_until=None, updated_at=now)
            )

    def cleanup(self, note_id: str, keep_audio: bool) -> None:
        folder = self.folder(note_id)
        (folder / "source").unlink(missing_ok=True)
        shutil.rmtree(folder / "pieces", ignore_errors=True)
        if not keep_audio:
            self.drop_audio(note_id)

    def drop_audio(self, note_id: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(update(notes).where(notes.c.id == note_id).values(audio_name=None))
        (self.folder(note_id) / "audio.ogg").unlink(missing_ok=True)

    def stale_recordings(self) -> list[str]:
        """Recordings that stopped getting audio (the page was closed or the phone died) are finished."""
        cutoff = clock.now() - timedelta(minutes=self.settings.stale_recording_minutes)
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(notes.c.id).where(notes.c.status == "recording", notes.c.updated_at < cutoff)
            ).all()
        done = []
        for r in rows:
            try:
                self.finish_recording(None, r.id)
                done.append(r.id)
            except (StoreError, NotFound):
                pass
        return done

    # ------------------------------------------------------------------ admin
    def admin_users(self, q: str = "") -> list:
        with self.engine.connect() as conn:
            stmt = select(users.c.id, users.c.email, users.c.is_admin, users.c.disabled, users.c.created_at)
            if q:
                stmt = stmt.where(users.c.email.contains(q.lower(), autoescape=True))
            rows = conn.execute(stmt.order_by(users.c.id.desc()).limit(200)).all()
            return [
                {
                    "id": r.id,
                    "email": r.email,
                    "is_admin": r.is_admin,
                    "disabled": r.disabled,
                    "minutes_today": quota.used(conn, f"user:{r.id}:min", quota.DAY),
                    "notes": conn.execute(
                        select(func.count()).select_from(notes).where(notes.c.user_id == r.id)
                    ).scalar_one(),
                }
                for r in rows
            ]

    def set_user(self, user_id: int, disabled: bool | None = None, daily_minutes: int | None = None) -> None:
        values: dict = {}
        if disabled is not None:
            values["disabled"] = disabled
        if daily_minutes is not None:
            values["daily_minutes"] = daily_minutes or None
        with self.engine.begin() as conn:
            conn.execute(update(users).where(users.c.id == user_id).values(**values))
            if disabled:
                conn.execute(delete(sessions).where(sessions.c.user_id == user_id))

    def stats(self) -> dict:
        with self.engine.connect() as conn:
            out = {
                "users": conn.execute(select(func.count()).select_from(users)).scalar_one(),
                "notes": conn.execute(select(func.count()).select_from(notes)).scalar_one(),
            }
            for status, n in conn.execute(select(notes.c.status, func.count()).group_by(notes.c.status)).all():
                out[f"notes_{status}"] = n
            out["minutes_24h"] = int(
                conn.execute(
                    select(func.coalesce(func.sum(usage.c.amount), 0)).where(
                        usage.c.key.like("user:%:min"), usage.c.created_at > clock.now() - quota.DAY
                    )
                ).scalar_one()
            )
            return out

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

    def maintenance(self) -> dict:
        now = clock.now()
        with self.engine.begin() as conn:
            stuck = conn.execute(
                select(notes.c.id).where(notes.c.status == "uploading", notes.c.created_at < now - timedelta(hours=2))
            ).all()
            done = {
                "usage": quota.purge(conn),
                "sessions": conn.execute(delete(sessions).where(sessions.c.expires_at < now)).rowcount,
                "abandoned_uploads": conn.execute(delete(notes).where(notes.c.id.in_([r.id for r in stuck]))).rowcount,
            }
        for r in stuck:
            shutil.rmtree(self.folder(r.id), ignore_errors=True)
        done["finished_recordings"] = len(self.stale_recordings())
        return done
