"""The answer loop: fallback, honest errors, limits, Stop."""

from __future__ import annotations

import asyncio

import pytest

from agora import quota
from agora.catalog import Catalog
from agora.chat import ChatService
from agora.config import ProviderCap, Settings
from agora.providers.base import Delta, Done, Model, Provider, UpstreamError
from agora.store import Store, StoreError


class Scripted(Provider):
    """A provider whose models do exactly what the test says: 'ok', 'fail429', 'fail400', 'hang', 'break'."""

    def __init__(self, name: str, plan: dict[str, str], vision: tuple[str, ...] = ()):
        super().__init__(None)
        self.name = name
        self.plan = plan
        self.vision = vision
        self.calls: list[str] = []

    async def models(self):
        return [Model(f"{self.name}:{m}", self.name, m, f"{self.name} {m}", vision=m in self.vision) for m in self.plan]

    async def stream(self, model, messages, max_tokens):
        self.calls.append(model.name)
        how = self.plan[model.name]
        if how == "fail429":
            raise UpstreamError("busy", status=429, retryable=True)
        if how == "fail400":
            raise UpstreamError("bad", status=400, retryable=False)
        if how == "hang":
            await asyncio.sleep(3600)
        for i, w in enumerate(["one ", "two ", "three ", "four ", "five"]):
            if how == "break" and i == 2:
                raise UpstreamError("lost connection", status=502, retryable=True)
            if how == "slow":
                await asyncio.sleep(0.05)
            yield Delta(w)
        yield Done(10, 5, "stop")


def setup(*providers, **settings_overrides):
    s = Settings.for_tests(demo_model=False, first_token_timeout=0.2, idle_timeout=0.3, **settings_overrides)
    store = Store(s)
    uid = store.signup("ana@example.com", "correct horse battery")
    user = store.session(store.login("ana@example.com", "correct horse battery")[0])[0]
    assert user.id == uid
    return ChatService(store, Catalog(s, None, list(providers))), store, user


async def answer(chat, user, text="hi", model="auto", conv=None, action="send", attachments=()):
    p = await chat.prepare(user, conv, text, list(attachments), model, action)
    return p, [e async for e in chat.run(p)]


def text_of(events):
    return "".join(e["text"] for e in events if e["type"] == "delta")


def test_answer_is_streamed_saved_and_counted():
    a = Scripted("gemini", {"flash": "ok"})
    chat, store, user = setup(a)

    async def go():
        p, ev = await answer(chat, user)
        assert ev[0]["type"] == "meta" and ev[-1]["type"] == "done"
        assert text_of(ev) == "one two three four five"
        conv = store.conversation(user.id, p.conversation_id)
        assert [m["role"] for m in conv["messages"]] == ["user", "assistant"]
        assert conv["messages"][1]["content"] == "one two three four five"
        assert store.usage_summary(user)["messages_today"] == 1

    asyncio.run(go())


def test_falls_back_when_a_model_is_busy_or_hangs():
    a = Scripted("gemini", {"flash": "fail429", "lite": "hang"})
    b = Scripted("openrouter", {"deepseek": "ok"})
    chat, _, user = setup(a, b)

    async def go():
        _, ev = await answer(chat, user)
        retries = [e for e in ev if e["type"] == "retry"]
        assert len(retries) == 2
        assert ev[-1]["model"] == "openrouter:deepseek" and ev[-1]["status"] == "done"
        # the 429 model is paused for a while, so the next question skips it without asking it
        a.calls.clear()
        await answer(chat, user)
        assert "flash" not in a.calls

    asyncio.run(go())


def test_a_refusal_is_not_retried_elsewhere():
    a = Scripted("gemini", {"flash": "fail400"})
    b = Scripted("openrouter", {"deepseek": "ok"})
    chat, _, user = setup(a, b)

    async def go():
        _, ev = await answer(chat, user)
        assert any(e["type"] == "error" and "refused" in e["message"] for e in ev)
        assert b.calls == []

    asyncio.run(go())


def test_all_busy_gives_an_honest_error_and_saves_nothing_made_up():
    a = Scripted("gemini", {"flash": "fail429"})
    b = Scripted("openrouter", {"deepseek": "hang"})
    chat, _store, user = setup(a, b)

    async def go():
        _p, ev = await answer(chat, user)
        assert any(e["type"] == "error" and "busy" in e["message"] for e in ev)
        assert ev[-1]["status"] == "error" and ev[-1]["model"] is None
        assert text_of(ev) == ""

    asyncio.run(go())


def test_a_break_mid_answer_keeps_the_words_and_says_so():
    a = Scripted("gemini", {"flash": "break"})
    chat, store, user = setup(a)

    async def go():
        p, ev = await answer(chat, user)
        assert text_of(ev).startswith("one two ")
        assert "cut off" in text_of(ev)
        saved = store.conversation(user.id, p.conversation_id)["messages"][-1]
        assert saved["status"] == "error"

    asyncio.run(go())


def test_provider_daily_cap_is_never_exceeded():
    a = Scripted("gemini", {"flash": "ok"})
    b = Scripted("openrouter", {"deepseek": "ok"})
    chat, _, user = setup(a, b)
    chat.settings.caps["gemini"] = ProviderCap(per_minute=100, per_day=2)

    async def go():
        for _ in range(5):
            await answer(chat, user)
        assert len(a.calls) == 2
        assert len(b.calls) == 3

    asyncio.run(go())


def test_per_person_message_limit():
    a = Scripted("gemini", {"flash": "ok"})
    chat, _, user = setup(a)
    chat.settings.limits.messages_per_minute = 2

    async def go():
        await answer(chat, user)
        await answer(chat, user)
        with pytest.raises(quota.OverLimit) as e:
            await answer(chat, user)
        assert e.value.retry_after > 0

    asyncio.run(go())


def test_stop_saves_what_arrived():
    a = Scripted("gemini", {"flash": "slow"})
    chat, store, user = setup(a)

    async def go():
        p = await chat.prepare(user, None, "hi", [], "auto", "send")
        gen = chat.run(p)
        got = []
        async for e in gen:
            got.append(e)
            if e["type"] == "delta":
                break
        await gen.aclose()  # what the site does when the person presses Stop
        saved = store.conversation(user.id, p.conversation_id)["messages"][-1]
        assert saved["role"] == "assistant" and saved["status"] == "stopped"
        assert saved["content"] == "one "

    asyncio.run(go())


def test_regenerate_and_edit():
    a = Scripted("gemini", {"flash": "ok"})
    chat, store, user = setup(a)

    async def go():
        p, _ = await answer(chat, user, "first question")
        await answer(chat, user, "", conv=p.conversation_id, action="regenerate")
        msgs = store.conversation(user.id, p.conversation_id)["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant"]
        await answer(chat, user, "better question", conv=p.conversation_id, action="edit")
        msgs = store.conversation(user.id, p.conversation_id)["messages"]
        assert msgs[0]["content"] == "better question" and len(msgs) == 2

    asyncio.run(go())


def test_images_only_go_to_models_that_can_see():
    a = Scripted("gemini", {"flash": "ok"}, vision=("flash",))
    b = Scripted("openrouter", {"deepseek": "ok"})
    chat, store, user = setup(b, a)
    aid = store.add_attachment(user, "cat.png", "image", "image/png", b"\x89PNG\r\n\x1a\nxx", None)

    async def go():
        _, ev = await answer(chat, user, "what is this", model="openrouter:deepseek", attachments=[aid])
        assert ev[-1]["model"] == "gemini:flash"
        assert b.calls == []

    asyncio.run(go())


def test_no_vision_model_is_a_clear_error():
    b = Scripted("openrouter", {"deepseek": "ok"})
    chat, store, user = setup(b)
    aid = store.add_attachment(user, "cat.png", "image", "image/png", b"\x89PNG\r\n\x1a\nxx", None)

    async def go():
        with pytest.raises(StoreError, match="read images"):
            await answer(chat, user, "what is this", attachments=[aid])

    asyncio.run(go())
