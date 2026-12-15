"""All reads and writes. Every call that reads or changes a person's things takes their user id and checks it, so
one person can never see or touch another's videos, clips, minutes or orders."""

from __future__ import annotations

import json
import math
import secrets
import shutil
from datetime import timedelta
from pathlib import Path

from sqlalchemy import and_, delete, func, insert, or_, select, update
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import IntegrityError

from . import clock, quota
from .config import Settings
from .db import clips, init, is_postgres, ledger, make_engine, orders, projects, sessions, usage, users
from .security import DUMMY_HASH, check_password, hash_password, new_id, new_token, sha256

SESSION_DAYS = 30
REF_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O or 1/I, so it's easy to type in a transfer comment
LAYOUTS = ("auto", "track", "center", "fit")


class StoreError(Exception):
    """Shown to the person as is."""


class NotFound(StoreError):
    def __init__(self, what: str = "This item"):
        super().__init__(f"{what} wasn't found.")


class NoMinutes(StoreError):
    def __init__(self, needed: int, have: int):
        super().__init__(
            f"This video needs {needed} minutes and you have {have}. Buy more minutes, or use only the first "
            f"{have} minutes of it."
        )
        self.needed, self.have = needed, have


def charge_for(seconds: float) -> int:
    """Whole minutes, rounded up, at least one."""
    return max(1, math.ceil(seconds / 60 - 1e-9)) * 60


class Store:
    def __init__(self, settings: Settings, engine: Engine | None = None):
        self.settings = settings
        self.engine = engine or make_engine(settings.database_url)
        init(self.engine)
        settings.data_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ files
    def folder(self, project_id: str) -> Path:
        if not project_id.isalnum():
            raise NotFound()
        path = self.settings.data_dir / "projects" / project_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ------------------------------------------------------------------ accounts
    def signup(self, email: str, password: str, ip: str = "-") -> int:
        email = email.strip().lower()
        if "@" not in email or "." not in email.split("@")[-1] or len(email) > 254 or " " in email:
            raise StoreError("Enter a valid email address.")
        if len(password) < 8:
            raise StoreError("Use a password of at least 8 characters.")
        if not self.settings.open_signup and email not in self.settings.admin_emails:
            raise StoreError("Sign-up is closed on this site.")
        now = clock.now()
        with self.engine.begin() as conn:
            try:
                quota.take(conn, f"signup:{ip}", [(self.settings.signups_per_ip_hour, timedelta(hours=1))], "signups")
            except quota.OverLimit as e:
                raise StoreError("Too many sign-ups from this network. Try again later.") from e
            try:
                uid = conn.execute(
                    insert(users).values(
                        email=email,
                        password_hash=hash_password(password),
                        is_admin=email in self.settings.admin_emails,
                        disabled=False,
                        paid=False,
                        created_at=now,
                    )
                ).inserted_primary_key[0]
            except IntegrityError as e:
                raise StoreError("An account with this email already exists. Sign in instead.") from e
            if self.settings.free_minutes > 0:
                self._credit(conn, uid, self.settings.free_minutes * 60, "Free minutes to try it", f"signup:{uid}")
        return int(uid)

    def login(self, email: str, password: str, ip: str = "-") -> tuple[str, str]:
        email = email.strip().lower()
        with self.engine.begin() as conn:
            try:
                quota.take(conn, f"login:{ip}", [(self.settings.logins_per_ip_15min, timedelta(minutes=15))], "logins")
            except quota.OverLimit as e:
                raise StoreError("Too many sign-in attempts. Wait a few minutes.") from e
        with self.engine.connect() as conn:
            row = conn.execute(select(users).where(users.c.email == email)).first()
        if not row:
            check_password(password, DUMMY_HASH)  # same time whether or not the email exists
            raise StoreError("Wrong email or password.")
        if not check_password(password, row.password_hash):
            raise StoreError("Wrong email or password.")
        if row.disabled:
            raise StoreError("This account is switched off. Contact the site owner.")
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
        """(user row, csrf token) for a valid session, else None."""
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
            row = conn.execute(select(users).where(users.c.id == user_id)).first()
        if not row or not check_password(old, row.password_hash):
            raise StoreError("The current password is wrong.")
        if len(new) < 8:
            raise StoreError("Use a password of at least 8 characters.")
        with self.engine.begin() as conn:
            conn.execute(update(users).where(users.c.id == user_id).values(password_hash=hash_password(new)))
            conn.execute(delete(sessions).where(sessions.c.user_id == user_id))

    def delete_account(self, user_id: int) -> None:
        with self.engine.connect() as conn:
            pids = [r.id for r in conn.execute(select(projects.c.id).where(projects.c.user_id == user_id))]
        with self.engine.begin() as conn:
            conn.execute(delete(users).where(users.c.id == user_id))
        for pid in pids:
            shutil.rmtree(self.settings.data_dir / "projects" / pid, ignore_errors=True)

    # ------------------------------------------------------------------ minutes
    def _credit(self, conn: Connection, user_id: int, seconds: int, reason: str, ref: str) -> bool:
        """Add a ledger entry once per ref. Returns False if that ref was already used."""
        exists = conn.execute(select(ledger.c.id).where(ledger.c.ref == ref)).first()
        if exists:
            return False
        conn.execute(
            insert(ledger).values(user_id=user_id, seconds=seconds, reason=reason, ref=ref, created_at=clock.now())
        )
        return True

    def _lock_user(self, conn: Connection, user_id: int) -> None:
        """Serialise balance changes for one person (SQLite already holds its single write lock)."""
        if is_postgres(conn):
            conn.execute(select(users.c.id).where(users.c.id == user_id).with_for_update())

    def _balance(self, conn: Connection, user_id: int) -> int:
        return int(
            conn.execute(
                select(func.coalesce(func.sum(ledger.c.seconds), 0)).where(ledger.c.user_id == user_id)
            ).scalar_one()
        )

    def balance(self, user_id: int) -> int:
        with self.engine.connect() as conn:
            return self._balance(conn, user_id)

    def history(self, user_id: int, limit: int = 50) -> list[dict]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(ledger).where(ledger.c.user_id == user_id).order_by(ledger.c.id.desc()).limit(limit)
            ).all()
        return [dict(r._mapping) for r in rows]

    # ------------------------------------------------------------------ projects
    def create_project(
        self,
        user_id: int,
        title: str,
        upload: Path,
        suffix: str,
        info,
        use_minutes: int | None = None,
        captions: Path | None = None,
        language: str | None = None,
    ) -> str:
        """Take a probed upload, charge its minutes and queue it. The upload file is moved into place."""
        limit = self.settings.max_video_minutes * 60
        if use_minutes:
            limit = min(limit, max(60, use_minutes * 60))
        duration = min(info.duration, limit)
        cost = charge_for(duration)
        pid = new_id()
        now = clock.now()
        folder = self.folder(pid)
        try:
            with self.engine.begin() as conn:
                self._lock_user(conn, user_id)
                have = self._balance(conn, user_id)
                if have < cost:
                    raise NoMinutes(cost // 60, have // 60)
                conn.execute(
                    insert(projects).values(
                        id=pid,
                        user_id=user_id,
                        title=(title.strip() or "Untitled video")[:200],
                        status="queued",
                        stage="Waiting for a free worker",
                        progress=0.0,
                        source_name="source" + suffix,
                        source_bytes=upload.stat().st_size,
                        captions_name="captions.srt" if captions else None,
                        duration=duration,
                        width=info.width,
                        height=info.height,
                        fps=info.fps,
                        has_audio=info.has_audio,
                        has_video=info.has_video,
                        language=language or None,
                        charged=cost,
                        free=False,
                        attempts=0,
                        created_at=now,
                        updated_at=now,
                    )
                )
                self._credit(conn, user_id, -cost, f"Video: {title.strip()[:80] or 'Untitled'}", f"analyze:{pid}")
                shutil.move(str(upload), folder / ("source" + suffix))
                if captions:
                    shutil.move(str(captions), folder / "captions.srt")
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return pid

    def create_sample(self, user_id: int) -> str:
        """The demo video with its transcript, free of charge, one per person."""
        sample = self.settings.sample_dir
        if not sample or not (sample / "sample.mp4").exists():
            raise StoreError("There's no sample video on this site.")
        with self.engine.connect() as conn:
            row = conn.execute(
                select(projects.c.id).where(projects.c.user_id == user_id, projects.c.free.is_(True))
            ).first()
        if row:
            return row.id
        from . import media

        info = media.probe(sample / "sample.mp4")
        pid = new_id()
        folder = self.folder(pid)
        shutil.copy(sample / "sample.mp4", folder / "source.mp4")
        words = (sample / "sample.words.json").read_text() if (sample / "sample.words.json").exists() else None
        now = clock.now()
        with self.engine.begin() as conn:
            conn.execute(
                insert(projects).values(
                    id=pid, user_id=user_id, title="Sample: a short fitness podcast", status="queued",
                    stage="Waiting for a free worker", progress=0.0, source_name="source.mp4",
                    source_bytes=(folder / "source.mp4").stat().st_size, duration=info.duration, width=info.width,
                    height=info.height, fps=info.fps, has_audio=info.has_audio, has_video=info.has_video,
                    language="en", words=words, transcriber="sample" if words else None, charged=0, free=True,
                    attempts=0, created_at=now, updated_at=now,
                )
            )  # fmt: skip
        return pid

    def _owned(self, conn: Connection, user_id: int, project_id: str):
        row = conn.execute(select(projects).where(projects.c.id == project_id, projects.c.user_id == user_id)).first()
        if not row:
            raise NotFound("This video")
        return row

    def projects(self, user_id: int) -> list[dict]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(projects).where(projects.c.user_id == user_id).order_by(projects.c.created_at.desc())
            ).all()
            counts = dict(
                conn.execute(
                    select(clips.c.project_id, func.count())
                    .where(clips.c.user_id == user_id)
                    .group_by(clips.c.project_id)
                ).all()
            )
        out = []
        for r in rows:
            d = self._project_dict(r)
            d["clip_count"] = counts.get(r.id, 0)
            out.append(d)
        return out

    @staticmethod
    def _project_dict(r) -> dict:
        return {
            "id": r.id,
            "title": r.title,
            "status": r.status,
            "stage": r.stage,
            "progress": round(r.progress or 0, 3),
            "duration": r.duration,
            "width": r.width,
            "height": r.height,
            "has_video": r.has_video,
            "language": r.language,
            "transcriber": r.transcriber,
            "ranker": r.ranker,
            "charged_minutes": (r.charged or 0) // 60,
            "free": r.free,
            "error": r.error,
            "has_source": bool(r.source_name),
            "created_at": r.created_at.isoformat(timespec="seconds"),
        }

    @staticmethod
    def _clip_dict(r) -> dict:
        return {
            "id": r.id,
            "rank": r.rank,
            "start": r.start,
            "end": r.end,
            "suggested_start": r.suggested_start,
            "suggested_end": r.suggested_end,
            "score": round(r.score, 3),
            "reasons": json.loads(r.reasons or "[]"),
            "text": r.text,
            "hook": r.hook or "",
            "show_hook": r.show_hook,
            "title": r.title or "",
            "hashtags": r.hashtags or "",
            "layout": r.layout,
            "plan": json.loads(r.plan) if r.plan else None,
            "style": r.style,
            "edits": json.loads(r.edits or "{}"),
            "status": r.status,
            "watermark": r.watermark,
            "has_output": bool(r.output_name),
            "has_thumb": bool(r.thumb_name),
            "renders": r.renders,
            "error": r.error,
            "rendered_at": r.rendered_at.isoformat(timespec="seconds") if r.rendered_at else None,
        }

    def project(self, user_id: int, project_id: str, with_words: bool = False) -> dict:
        with self.engine.connect() as conn:
            r = self._owned(conn, user_id, project_id)
            cl = conn.execute(select(clips).where(clips.c.project_id == project_id).order_by(clips.c.rank)).all()
        d = self._project_dict(r)
        d["clips"] = [self._clip_dict(c) for c in cl]
        if with_words:
            d["words"] = json.loads(r.words) if r.words else []
        return d

    def words(self, user_id: int, project_id: str) -> list:
        with self.engine.connect() as conn:
            r = self._owned(conn, user_id, project_id)
        return json.loads(r.words) if r.words else []

    def source_path(self, user_id: int, project_id: str) -> Path:
        with self.engine.connect() as conn:
            r = self._owned(conn, user_id, project_id)
        if not r.source_name:
            raise NotFound("The uploaded video")
        path = self.folder(project_id) / r.source_name
        if not path.exists():
            raise NotFound("The uploaded video")
        return path

    def rename(self, user_id: int, project_id: str, title: str) -> None:
        title = title.strip()[:200]
        if not title:
            raise StoreError("Give the video a name.")
        with self.engine.begin() as conn:
            self._owned(conn, user_id, project_id)
            conn.execute(update(projects).where(projects.c.id == project_id).values(title=title))

    def delete_project(self, user_id: int, project_id: str) -> None:
        with self.engine.begin() as conn:
            r = self._owned(conn, user_id, project_id)
            if r.status == "queued" and r.attempts == 0:
                # deleted before any work was done: give the minutes back
                self._refund(conn, r, f"Refund: {r.title[:80]} deleted before processing")
            conn.execute(delete(projects).where(projects.c.id == project_id))
        shutil.rmtree(self.settings.data_dir / "projects" / project_id, ignore_errors=True)

    def _round(self, conn: Connection, project_id: str) -> int:
        """How many times this video has been charged, minus one (a retry after a refund charges again)."""
        return max(
            0,
            conn.execute(
                select(func.count()).where(
                    or_(ledger.c.ref == f"analyze:{project_id}", ledger.c.ref.like(f"analyze:{project_id}:r%"))
                )
            ).scalar_one()
            - 1,
        )

    @staticmethod
    def _suffix(n: int) -> str:
        return f":r{n}" if n else ""

    def _refund(self, conn: Connection, row, reason: str) -> None:
        if row.charged and not row.free:
            n = self._round(conn, row.id)
            self._credit(conn, row.user_id, row.charged, reason, f"refund:{row.id}{self._suffix(n)}")

    def retry(self, user_id: int, project_id: str) -> None:
        """Try a failed video again. Its minutes were refunded when it failed, so they're charged again."""
        with self.engine.begin() as conn:
            r = self._owned(conn, user_id, project_id)
            if r.status != "error":
                raise StoreError("Only a video that failed can be tried again.")
            if not r.source_name:
                raise StoreError("The uploaded video was deleted. Upload it again.")
            if r.charged and not r.free:
                n = self._round(conn, project_id)
                refunded = conn.execute(
                    select(ledger.c.id).where(ledger.c.ref == f"refund:{project_id}{self._suffix(n)}")
                ).first()
                if refunded:
                    self._lock_user(conn, user_id)
                    have = self._balance(conn, user_id)
                    if have < r.charged:
                        raise NoMinutes(r.charged // 60, have // 60)
                    self._credit(conn, user_id, -r.charged, f"Video (tried again): {r.title[:80]}",
                                 f"analyze:{project_id}:r{n + 1}")  # fmt: skip
            conn.execute(
                update(projects)
                .where(projects.c.id == project_id)
                .values(status="queued", stage="Waiting for a free worker", progress=0.0, error=None, attempts=0,
                        lease_until=None, updated_at=clock.now())
            )  # fmt: skip

    # ------------------------------------------------------------------ analysis jobs
    def claim_project(self) -> dict | None:
        now = clock.now()
        with self.engine.begin() as conn:
            stmt = (
                select(projects)
                .where(
                    or_(
                        projects.c.status == "queued",
                        and_(projects.c.status == "working", projects.c.lease_until < now),
                    )
                )
                .order_by(projects.c.updated_at)
                .limit(1)
            )
            if is_postgres(conn):
                stmt = stmt.with_for_update(skip_locked=True)
            row = conn.execute(stmt).first()
            if not row:
                return None
            if row.attempts >= self.settings.job_attempts:
                self._fail_project(conn, row, row.error or "Processing stopped several times.", final=True)
            else:
                conn.execute(
                    update(projects)
                    .where(projects.c.id == row.id)
                    .values(status="working", attempts=row.attempts + 1, updated_at=now,
                            lease_until=now + timedelta(seconds=self.settings.lease_seconds))
                )  # fmt: skip
                return dict(row._mapping) | {"attempt": row.attempts + 1}
        return self.claim_project()  # that one ran out of tries; look for the next

    def heartbeat(self, project_id: str, stage: str, progress: float) -> None:
        now = clock.now()
        with self.engine.begin() as conn:
            n = conn.execute(
                update(projects)
                .where(projects.c.id == project_id, projects.c.status == "working")
                .values(stage=stage[:80], progress=progress, updated_at=now,
                        lease_until=now + timedelta(seconds=self.settings.lease_seconds))
            ).rowcount  # fmt: skip
        if not n:
            raise NotFound("This video")

    def save_words(self, project_id: str, words_json: str, language: str | None, transcriber: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                update(projects)
                .where(projects.c.id == project_id)
                .values(words=words_json, language=language, transcriber=transcriber)
            )

    def finish_analysis(self, project_id: str, found: list[dict], ranker: str) -> None:
        """Save the suggested clips and mark the video ready (all in one transaction)."""
        now = clock.now()
        with self.engine.begin() as conn:
            row = conn.execute(select(projects).where(projects.c.id == project_id)).first()
            if not row or row.status != "working":
                raise NotFound("This video")
            user = conn.execute(select(users.c.paid).where(users.c.id == row.user_id)).first()
            conn.execute(delete(clips).where(clips.c.project_id == project_id))
            for rank, c in enumerate(found):
                conn.execute(
                    insert(clips).values(
                        id=c.get("id") or new_id(), project_id=project_id, user_id=row.user_id, rank=rank,
                        start=c["start"], end=c["end"], suggested_start=c["start"], suggested_end=c["end"],
                        score=c["score"], reasons=json.dumps(c.get("reasons", []), ensure_ascii=False),
                        text=c.get("text", ""), hook=c.get("hook", "")[:200], show_hook=True,
                        title=c.get("title", "")[:200], hashtags=" ".join(c.get("hashtags", []))[:300],
                        layout="auto", plan=json.dumps(c["plan"]) if c.get("plan") else None, style="bold",
                        edits="{}", status="draft", watermark=not (user and user.paid), thumb_name=c.get("thumb"),
                        renders=0, attempts=0, created_at=now, updated_at=now,
                    )
                )  # fmt: skip
            conn.execute(
                update(projects)
                .where(projects.c.id == project_id)
                .values(status="ready", stage=None, progress=1.0, error=None, lease_until=None, ranker=ranker,
                        updated_at=now)
            )  # fmt: skip

    def _fail_project(self, conn: Connection, row, message: str, final: bool) -> None:
        now = clock.now()
        if final:
            self._refund(conn, row, f"Refund: {row.title[:80]} couldn't be processed")
            conn.execute(
                update(projects)
                .where(projects.c.id == row.id)
                .values(status="error", error=message[:500], stage=None, lease_until=None, updated_at=now)
            )
        else:
            conn.execute(
                update(projects)
                .where(projects.c.id == row.id)
                .values(status="queued", error=message[:500], stage="Waiting to try again", lease_until=None,
                        updated_at=now)
            )  # fmt: skip

    def fail_project(self, project_id: str, message: str, retry: bool) -> None:
        with self.engine.begin() as conn:
            row = conn.execute(select(projects).where(projects.c.id == project_id)).first()
            if not row or row.status != "working":
                return
            final = not retry or row.attempts >= self.settings.job_attempts
            self._fail_project(conn, row, message, final)

    # ------------------------------------------------------------------ clips
    def _owned_clip(self, conn: Connection, user_id: int, clip_id: str):
        row = conn.execute(select(clips).where(clips.c.id == clip_id, clips.c.user_id == user_id)).first()
        if not row:
            raise NotFound("This clip")
        return row

    def clip(self, user_id: int, clip_id: str) -> dict:
        with self.engine.connect() as conn:
            r = self._owned_clip(conn, user_id, clip_id)
        return self._clip_dict(r) | {"project_id": r.project_id}

    def clip_file(self, user_id: int, clip_id: str, kind: str) -> Path:
        with self.engine.connect() as conn:
            r = self._owned_clip(conn, user_id, clip_id)
        name = {"video": r.output_name, "thumb": r.thumb_name}.get(kind)
        if kind == "srt" and r.output_name:
            name = r.output_name.rsplit(".", 1)[0] + ".srt"
        if not name:
            raise NotFound("This file")
        path = self.folder(r.project_id) / "clips" / name
        if not path.exists():
            raise NotFound("This file")
        return path

    def update_clip(self, user_id: int, clip_id: str, changes: dict) -> dict:
        allowed: dict = {}
        with self.engine.begin() as conn:
            r = self._owned_clip(conn, user_id, clip_id)
            p = conn.execute(select(projects).where(projects.c.id == r.project_id)).first()
            if r.status in ("queued", "working"):
                raise StoreError("This clip is being made. Wait until it's done to change it.")
            start = float(changes.get("start", r.start))
            end = float(changes.get("end", r.end))
            if "start" in changes or "end" in changes:
                limit = p.duration
                start, end = max(0.0, min(start, limit)), max(0.0, min(end, limit))
                if end - start < 3:
                    raise StoreError("A clip has to be at least 3 seconds long.")
                if end - start > 180:
                    raise StoreError("A clip can be at most 3 minutes long.")
                allowed.update(start=round(start, 3), end=round(end, 3))
                if abs(start - r.start) > 0.01 or abs(end - r.end) > 0.01:
                    allowed["edits"] = "{}"  # caption chunks are recounted for new times
            if "layout" in changes:
                if changes["layout"] not in LAYOUTS:
                    raise StoreError("Unknown layout.")
                allowed["layout"] = changes["layout"]
            if "style" in changes:
                from .captions import STYLES

                if changes["style"] not in STYLES:
                    raise StoreError("Unknown caption style.")
                allowed["style"] = changes["style"]
            for key, size in (("hook", 120), ("title", 200), ("hashtags", 300)):
                if key in changes:
                    allowed[key] = str(changes[key] or "").strip()[:size]
            if "show_hook" in changes:
                allowed["show_hook"] = bool(changes["show_hook"])
            if "edits" in changes and "edits" not in allowed:
                edits = changes["edits"] or {}
                if not isinstance(edits, dict) or len(edits) > 500:
                    raise StoreError("Caption changes couldn't be read.")
                clean_edits = {str(int(k)): str(v)[:120] for k, v in edits.items()}
                allowed["edits"] = json.dumps(clean_edits, ensure_ascii=False)
            if allowed:
                if r.status == "done":
                    allowed["status"] = "draft"  # needs rendering again; the old file stays until then
                allowed["updated_at"] = clock.now()
                conn.execute(update(clips).where(clips.c.id == clip_id).values(**allowed))
            row = conn.execute(select(clips).where(clips.c.id == clip_id)).first()
        return self._clip_dict(row)

    def queue_render(self, user_id: int, clip_id: str) -> None:
        with self.engine.begin() as conn:
            r = self._owned_clip(conn, user_id, clip_id)
            p = conn.execute(select(projects).where(projects.c.id == r.project_id)).first()
            if not p.source_name:
                raise StoreError("The uploaded video was deleted after a while. Upload it again to make clips.")
            if r.status in ("queued", "working"):
                return
            total = conn.execute(
                select(func.coalesce(func.sum(clips.c.renders), 0)).where(clips.c.project_id == r.project_id)
            ).scalar_one()
            if total >= self.settings.renders_per_project:
                raise StoreError("This video has reached its limit of clip renders.")
            waiting = conn.execute(
                select(func.count()).where(clips.c.user_id == user_id, clips.c.status.in_(("queued", "working")))
            ).scalar_one()
            if waiting >= self.settings.queued_renders_per_user:
                raise StoreError(f"You have {waiting} clips being made. Wait for some to finish first.")
            paid = conn.execute(select(users.c.paid).where(users.c.id == user_id)).scalar_one()
            conn.execute(
                update(clips)
                .where(clips.c.id == clip_id)
                .values(status="queued", error=None, attempts=0, lease_until=None, watermark=not paid,
                        updated_at=clock.now())
            )  # fmt: skip

    def claim_render(self) -> dict | None:
        now = clock.now()
        with self.engine.begin() as conn:
            stmt = (
                select(clips)
                .where(or_(clips.c.status == "queued", and_(clips.c.status == "working", clips.c.lease_until < now)))
                .order_by(clips.c.updated_at)
                .limit(1)
            )
            if is_postgres(conn):
                stmt = stmt.with_for_update(skip_locked=True)
            row = conn.execute(stmt).first()
            if not row:
                return None
            if row.attempts >= self.settings.job_attempts:
                conn.execute(
                    update(clips)
                    .where(clips.c.id == row.id)
                    .values(status="error", lease_until=None, error=row.error or "Rendering stopped several times.")
                )
            else:
                conn.execute(
                    update(clips)
                    .where(clips.c.id == row.id)
                    .values(status="working", attempts=row.attempts + 1, updated_at=now,
                            lease_until=now + timedelta(seconds=self.settings.lease_seconds))
                )  # fmt: skip
                p = conn.execute(select(projects).where(projects.c.id == row.project_id)).first()
                return {"clip": dict(row._mapping), "project": dict(p._mapping)}
        return self.claim_render()  # that one ran out of tries; look for the next

    def finish_render(self, clip_id: str, output_name: str, plan: dict | None) -> None:
        now = clock.now()
        with self.engine.begin() as conn:
            values = dict(status="done", output_name=output_name, error=None, lease_until=None, rendered_at=now,
                          updated_at=now, renders=clips.c.renders + 1)  # fmt: skip
            if plan is not None:
                values["plan"] = json.dumps(plan)
            conn.execute(update(clips).where(clips.c.id == clip_id, clips.c.status == "working").values(**values))

    def fail_render(self, clip_id: str, message: str, retry: bool) -> None:
        with self.engine.begin() as conn:
            row = conn.execute(select(clips).where(clips.c.id == clip_id)).first()
            if not row or row.status != "working":
                return
            final = not retry or row.attempts >= self.settings.job_attempts
            conn.execute(
                update(clips)
                .where(clips.c.id == clip_id)
                .values(status="error" if final else "queued", error=message[:500], lease_until=None,
                        updated_at=clock.now())
            )  # fmt: skip

    # ------------------------------------------------------------------ orders
    def _reference(self) -> str:
        return "RS-" + "".join(secrets.choice(REF_ALPHABET) for _ in range(6))

    def create_order(self, user_id: int, pack_key: str, method: str) -> str:
        pack = self.settings.pack(pack_key)
        if not pack:
            raise StoreError("Pick one of the packs.")
        if method not in ("kaspi", "international"):
            raise StoreError("Pick how you'll pay.")
        if method == "kaspi" and not self.settings.pay_kaspi:
            raise StoreError("Kaspi payments aren't set up on this site yet.")
        if method == "international" and not self.settings.pay_international:
            raise StoreError("International payments aren't set up on this site yet.")
        amount, currency = (pack.price_kzt, "KZT") if method == "kaspi" else (pack.price_usd, "USD")
        with self.engine.begin() as conn:
            open_orders = conn.execute(
                select(func.count()).where(orders.c.user_id == user_id, orders.c.status.in_(("pending", "claimed")))
            ).scalar_one()
            if open_orders >= self.settings.max_pending_orders:
                raise StoreError("You already have orders waiting. Finish or cancel one first.")
            for _ in range(20):
                ref = self._reference()
                if not conn.execute(select(orders.c.id).where(orders.c.reference == ref)).first():
                    break
            oid = new_id()
            conn.execute(
                insert(orders).values(
                    id=oid, user_id=user_id, pack=pack.key, minutes=pack.minutes, amount=amount, currency=currency,
                    method=method, reference=ref, status="pending", created_at=clock.now(),
                )
            )  # fmt: skip
        return oid

    def order(self, user_id: int, order_id: str) -> dict:
        with self.engine.connect() as conn:
            r = conn.execute(select(orders).where(orders.c.id == order_id, orders.c.user_id == user_id)).first()
        if not r:
            raise NotFound("This order")
        return dict(r._mapping)

    def orders(self, user_id: int) -> list[dict]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(orders).where(orders.c.user_id == user_id).order_by(orders.c.created_at.desc())
            ).all()
        return [dict(r._mapping) for r in rows]

    def claim_paid(self, user_id: int, order_id: str, note: str) -> None:
        note = " ".join(note.split())[:300]
        if len(note) < 2:
            raise StoreError("Write the name on the payment (or the last digits of the card or wallet).")
        with self.engine.begin() as conn:
            n = conn.execute(
                update(orders)
                .where(
                    orders.c.id == order_id,
                    orders.c.user_id == user_id,
                    orders.c.status.in_(("pending", "claimed")),
                )
                .values(status="claimed", payer_note=note)
            ).rowcount
        if not n:
            raise StoreError("This order can't be changed any more.")

    def cancel_order(self, user_id: int, order_id: str) -> None:
        with self.engine.begin() as conn:
            n = conn.execute(
                update(orders)
                .where(orders.c.id == order_id, orders.c.user_id == user_id, orders.c.status == "pending")
                .values(status="cancelled", decided_at=clock.now())
            ).rowcount
        if not n:
            raise StoreError("Only an order you haven't marked as paid can be cancelled.")

    # ------------------------------------------------------------------ admin
    def admin_orders(self, status: str | None = None) -> list[dict]:
        with self.engine.connect() as conn:
            stmt = select(orders, users.c.email).join(users, users.c.id == orders.c.user_id)
            if status:
                stmt = stmt.where(orders.c.status == status)
            rows = conn.execute(stmt.order_by(orders.c.created_at.desc()).limit(200)).all()
        return [dict(r._mapping) for r in rows]

    def approve(self, admin_id: int, order_id: str, note: str = "") -> bool:
        """Add the minutes once. Approving twice (two clicks, two admins) adds them once."""
        with self.engine.begin() as conn:
            r = conn.execute(select(orders).where(orders.c.id == order_id)).first()
            if not r:
                raise NotFound("This order")
            if r.status == "approved":
                return False
            if r.status not in ("pending", "claimed"):
                raise StoreError(f"This order is {r.status} and can't be approved.")
            self._lock_user(conn, r.user_id)
            added = self._credit(conn, r.user_id, r.minutes * 60, f"Bought {r.minutes} minutes ({r.reference})",
                                 f"order:{order_id}")  # fmt: skip
            conn.execute(
                update(orders)
                .where(orders.c.id == order_id)
                .values(status="approved", decided_at=clock.now(), decided_by=admin_id, admin_note=note[:300] or None)
            )
            conn.execute(update(users).where(users.c.id == r.user_id).values(paid=True))
            # clips not rendered yet lose the watermark too
            conn.execute(
                update(clips).where(clips.c.user_id == r.user_id, clips.c.status == "draft").values(watermark=False)
            )
        return added

    def reject(self, admin_id: int, order_id: str, note: str) -> None:
        with self.engine.begin() as conn:
            n = conn.execute(
                update(orders)
                .where(orders.c.id == order_id, orders.c.status.in_(("pending", "claimed")))
                .values(status="rejected", decided_at=clock.now(), decided_by=admin_id, admin_note=note[:300] or None)
            ).rowcount
        if not n:
            raise StoreError("This order can't be rejected now.")

    def grant(self, admin_id: int, user_id: int, minutes: int, note: str) -> None:
        if not -100000 <= minutes <= 100000 or minutes == 0:
            raise StoreError("Enter a number of minutes.")
        with self.engine.begin() as conn:
            if not conn.execute(select(users.c.id).where(users.c.id == user_id)).first():
                raise NotFound("This person")
            self._lock_user(conn, user_id)
            self._credit(conn, user_id, minutes * 60, (note or "Added by the site owner")[:200],
                         f"grant:{admin_id}:{new_id()}")  # fmt: skip

    def admin_users(self, q: str = "") -> list[dict]:
        with self.engine.connect() as conn:
            bal = (
                select(ledger.c.user_id, func.sum(ledger.c.seconds).label("seconds"))
                .group_by(ledger.c.user_id)
                .subquery()
            )
            stmt = select(users, func.coalesce(bal.c.seconds, 0).label("seconds")).outerjoin(
                bal, bal.c.user_id == users.c.id
            )
            if q:
                stmt = stmt.where(users.c.email.contains(q.lower()))
            rows = conn.execute(stmt.order_by(users.c.created_at.desc()).limit(200)).all()
        return [
            {"id": r.id, "email": r.email, "is_admin": r.is_admin, "disabled": r.disabled, "paid": r.paid,
             "minutes": int(r.seconds) // 60, "created_at": r.created_at.isoformat(timespec="minutes")}
            for r in rows
        ]  # fmt: skip

    def set_disabled(self, user_id: int, disabled: bool) -> None:
        with self.engine.begin() as conn:
            conn.execute(update(users).where(users.c.id == user_id).values(disabled=disabled))
            if disabled:
                conn.execute(delete(sessions).where(sessions.c.user_id == user_id))

    def stats(self) -> dict:
        with self.engine.connect() as conn:
            count = lambda t, *w: conn.execute(select(func.count()).select_from(t).where(*w)).scalar_one()  # noqa: E731
            paid = conn.execute(
                select(orders.c.currency, func.sum(orders.c.amount))
                .where(orders.c.status == "approved")
                .group_by(orders.c.currency)
            ).all()
            return {
                "users": count(users),
                "paying_users": count(users, users.c.paid.is_(True)),
                "videos": count(projects),
                "videos_waiting": count(projects, projects.c.status.in_(("queued", "working"))),
                "clips": count(clips),
                "clips_rendered": count(clips, clips.c.output_name.is_not(None)),
                "renders_waiting": count(clips, clips.c.status.in_(("queued", "working"))),
                "orders_to_check": count(orders, orders.c.status == "claimed"),
                "revenue": {cur: int(total) for cur, total in paid},
            }

    # ------------------------------------------------------------------ housekeeping
    def take_provider(self, provider: str) -> None:
        s = self.settings
        with self.engine.begin() as conn:
            quota.take(conn, f"provider:{provider}",
                       [(s.gemini_per_minute, quota.MINUTE), (s.gemini_per_day, quota.DAY)], "provider")  # fmt: skip

    def maintenance(self) -> dict:
        """Delete expired sessions, old counters, and videos and renders older than keep_days."""
        cutoff = clock.now() - timedelta(days=self.settings.keep_days)
        removed = 0
        with self.engine.begin() as conn:
            conn.execute(delete(sessions).where(sessions.c.expires_at < clock.now()))
            quota.purge(conn)
            old = conn.execute(
                select(projects.c.id).where(
                    projects.c.created_at < cutoff,
                    projects.c.source_name.is_not(None),
                    projects.c.status.in_(("ready", "error")),
                )
            ).all()
            for (pid,) in old:
                busy = conn.execute(
                    select(clips.c.id).where(clips.c.project_id == pid, clips.c.status.in_(("queued", "working")))
                ).first()
                if busy:
                    continue
                conn.execute(update(projects).where(projects.c.id == pid).values(source_name=None))
                conn.execute(update(clips).where(clips.c.project_id == pid).values(output_name=None, status="draft"))
                shutil.rmtree(self.settings.data_dir / "projects" / pid, ignore_errors=True)
                removed += 1
        return {"projects_cleared": removed}

    def counts_for_tests(self) -> dict:
        with self.engine.connect() as conn:
            return {
                "ledger": conn.execute(select(func.count()).select_from(ledger)).scalar_one(),
                "usage": conn.execute(select(func.count()).select_from(usage)).scalar_one(),
            }
