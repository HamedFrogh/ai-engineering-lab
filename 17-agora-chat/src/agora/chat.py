"""One question in, one streamed answer out: limits, model choice, fallback, saving."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from . import quota
from .catalog import Catalog
from .context import build, estimate
from .providers.base import Delta, Done, Model, UpstreamError
from .store import MAX_MESSAGE_CHARS, Store, StoreError

log = logging.getLogger("agora.chat")
ACTIONS = ("send", "regenerate", "edit")
RATE_LIMIT_PAUSE = 10.0  # seconds to leave a model alone after it says "too many requests"


@dataclass
class Prepared:
    user_id: int
    conversation_id: str
    title: str
    new: bool
    chain: list[Model]


def _title(text: str, files: list) -> str:
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if not first and files:
        first = f"About {files[0].name}"
    first = first or "New chat"
    return first if len(first) <= 60 else first[:57].rstrip() + "..."


def _short(e: BaseException) -> str:
    if isinstance(e, quota.OverLimit):
        return "it reached this site's share of its free limit"
    if isinstance(e, UpstreamError):
        if e.status == 429:
            return "it's rate-limited right now"
        if e.status == 404:
            return "it isn't available"
        if e.status and e.status >= 500:
            return "it's overloaded or down"
        return "it returned an error"
    if isinstance(e, TimeoutError):
        return "it didn't start answering in time"
    if isinstance(e, httpx.HTTPError):
        return "it couldn't be reached"
    return "it failed"


class ChatService:
    def __init__(self, store: Store, catalog: Catalog):
        self.store = store
        self.catalog = catalog
        self.settings = store.settings
        # Models and providers to skip for a while (monotonic deadline), so a provider that is at its
        # free limit isn't asked again and again by everyone at once.
        self.paused: dict[str, float] = {}

    def _paused(self, model: Model) -> bool:
        now = time.monotonic()
        return self.paused.get(model.provider, 0) > now or self.paused.get(model.id, 0) > now

    def _pause(self, key: str, seconds: float) -> None:
        self.paused[key] = max(self.paused.get(key, 0), time.monotonic() + seconds)

    async def prepare(
        self,
        user,
        conversation_id: str | None,
        text: str,
        attachment_ids: list[str],
        model_id: str | None,
        action: str = "send",
    ) -> Prepared:
        """Everything that can be refused is refused here, before the answer starts streaming."""
        if action not in ACTIONS:
            raise StoreError("Unknown action.")
        text = (text or "").strip()
        if len(text) > MAX_MESSAGE_CHARS:
            raise StoreError(f"Messages can be up to {MAX_MESSAGE_CHARS:,} characters. Attach long text as a file.")
        files = []
        if action == "send":
            files = await asyncio.to_thread(self.store.pending_attachments, user.id, attachment_ids[:10])
            if not text and not files:
                raise StoreError("Write a message or attach a file.")
        elif action == "edit" and not text:
            raise StoreError("The question can't be empty.")
        if action != "send" and not conversation_id:
            raise StoreError("Pick a chat first.")

        needs_vision = any(f.kind == "image" for f in files)
        if action != "send":
            turns = await asyncio.to_thread(self.store.turns, user.id, conversation_id)
            last_user = next((t for t in reversed(turns) if t.role == "user"), None)
            needs_vision = bool(last_user and last_user.images)
            if not last_user:
                raise StoreError("This chat has no question to answer yet.")
        chain = await self.catalog.chain(model_id, needs_vision)
        if not chain:
            if needs_vision:
                raise StoreError("None of the models available right now can read images.")
            raise StoreError("That model isn't available right now. Pick another one.")

        estimated = estimate(text) + sum(estimate(f.text or "") for f in files) + 300 * needs_vision
        await asyncio.to_thread(self.store.take_message, user, estimated)

        new = False
        title = ""
        if not conversation_id:
            title = _title(text, files)
            conversation_id = await asyncio.to_thread(self.store.create_conversation, user.id, title, chain[0].id)
            new = True
        if action == "send":
            await asyncio.to_thread(self.store.add_user_message, user.id, conversation_id, text, [f.id for f in files])
        elif action == "regenerate":
            with contextlib.suppress(StoreError):  # after a failed answer there may be nothing to drop
                await asyncio.to_thread(self.store.drop_last_answer, user.id, conversation_id)
        else:
            await asyncio.to_thread(self.store.edit_last_question, user.id, conversation_id, text)
        return Prepared(user.id, conversation_id, title, new, chain)

    async def run(self, p: Prepared) -> AsyncIterator[dict]:
        s = self.settings
        yield {"type": "meta", "conversation_id": p.conversation_id, "title": p.title, "new": p.new}
        turns = await asyncio.to_thread(self.store.turns, p.user_id, p.conversation_id)
        parts: list[str] = []
        used: Model | None = None
        tokens_in = tokens_out = 0
        status = "error"
        gen = None
        saving = False
        try:
            for k, model in enumerate(p.chain):
                if self._paused(model):
                    if k == 0:
                        yield {"type": "retry", "model": model.label, "reason": "it's at its free limit right now"}
                    continue
                try:
                    await asyncio.to_thread(self.store.take_provider, model.provider)
                except quota.OverLimit as e:
                    self._pause(model.provider, min(e.retry_after, 60))
                    yield {"type": "retry", "model": model.label, "reason": _short(e)}
                    continue
                messages, est_in, dropped = build(s.system_prompt, turns, model.context, model.vision)
                if dropped:
                    log.info("conversation %s: %d older turns left out for %s", p.conversation_id, dropped, model.id)
                provider = self.catalog.provider(model)
                gen = provider.stream(model, messages, s.limits.max_reply_tokens).__aiter__()
                try:
                    first = await asyncio.wait_for(gen.__anext__(), s.first_token_timeout)
                except StopAsyncIteration:
                    gen = None
                    yield {"type": "retry", "model": model.label, "reason": "it sent an empty answer"}
                    continue
                except (UpstreamError, TimeoutError, httpx.HTTPError) as e:
                    log.warning("model %s failed before answering: %r", model.id, e)
                    with contextlib.suppress(Exception):
                        await gen.aclose()
                    gen = None
                    if isinstance(e, UpstreamError) and e.status == 429:
                        self._pause(model.id, RATE_LIMIT_PAUSE)
                    if isinstance(e, UpstreamError) and not e.retryable:
                        yield {"type": "error", "message": f"{model.label} refused this request: {e}"}
                        break
                    yield {"type": "retry", "model": model.label, "reason": _short(e)}
                    continue

                used = model
                tokens_in = est_in
                yield {"type": "model", "model": model.id, "label": model.label}
                event = first
                while True:
                    if isinstance(event, Delta):
                        parts.append(event.text)
                        yield {"type": "delta", "text": event.text}
                    elif isinstance(event, Done):
                        tokens_in = event.tokens_in or est_in
                        tokens_out = event.tokens_out or estimate("".join(parts))
                        status = "done"
                        if event.finish in ("length", "max_tokens"):
                            note = "\n\n_[The answer reached the length limit.]_"
                            parts.append(note)
                            yield {"type": "delta", "text": note}
                        break
                    try:
                        event = await asyncio.wait_for(gen.__anext__(), s.idle_timeout)
                    except StopAsyncIteration:
                        status = "done"
                        break
                    except (UpstreamError, TimeoutError, httpx.HTTPError) as e:
                        log.warning("model %s failed mid-answer: %r", model.id, e)
                        note = f"\n\n_[The answer was cut off because {_short(e)}.]_"
                        parts.append(note)
                        yield {"type": "delta", "text": note}
                        status = "error"
                        break
                gen = None
                break
            else:
                yield {
                    "type": "error",
                    "message": "All the free models are busy or unavailable right now. Wait a minute and try again.",
                }
            if used and not tokens_out:
                tokens_out = estimate("".join(parts))
            saving = True
            mid = await asyncio.to_thread(
                self.store.save_answer,
                p.user_id,
                p.conversation_id,
                "".join(parts),
                used.id if used else None,
                status,
                tokens_in,
                tokens_out,
            )
        except (asyncio.CancelledError, GeneratorExit):
            # The person pressed Stop or closed the page: keep what arrived so far.
            if saving:  # the normal save is already running in its thread and will finish
                raise
            if gen is not None:
                with contextlib.suppress(Exception):
                    asyncio.get_running_loop().create_task(gen.aclose())
            self.store.save_answer(
                p.user_id,
                p.conversation_id,
                "".join(parts),
                used.id if used else None,
                "stopped",
                tokens_in if used else 0,
                estimate("".join(parts)) if parts else 0,
            )
            raise
        yield {
            "type": "done",
            "message_id": mid,
            "model": used.id if used else None,
            "status": status,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
        }
