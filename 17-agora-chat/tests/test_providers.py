"""Each provider against a fake server that speaks its real wire format."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from agora.fakes import Behaviour, Upstream, create_upstream
from agora.providers.base import ChatMessage, Delta, Done, UpstreamError
from agora.providers.demo import Demo
from agora.providers.gemini import Gemini
from agora.providers.ollama import Ollama
from agora.providers.openrouter import OpenRouter

VISION = {
    "gemini-3.8-flash": True,
    "meta-llama/llama-4-scout:free": True,
    "deepseek/deepseek-chat:free": False,
    "llama3.2:3b": False,
    "llava:7b": True,
}


def upstream(**behaviour) -> tuple[Upstream, httpx.AsyncClient]:
    up = Upstream(vision=dict(VISION))
    for name, beh in behaviour.items():
        up.behaviour[name] = beh
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_upstream(up)), base_url="http://up")
    return up, client


async def collect(provider, model, messages, max_tokens=256):
    text, done = "", None
    async for ev in provider.stream(model, messages, max_tokens):
        if isinstance(ev, Delta):
            text += ev.text
        elif isinstance(ev, Done):
            done = ev
    return text, done


MSGS = [ChatMessage("system", "be brief"), ChatMessage("user", "hello U7-abcdef")]


def run(coro):
    return asyncio.run(coro)


def test_gemini_streams_and_counts_tokens():
    async def go():
        up, client = upstream()
        g = Gemini(client, "key", ["gemini-3.8-flash"], "http://up/gemini")
        (model,) = await g.models()
        text, done = await collect(g, model, MSGS)
        assert "gemini-3.8-flash" in text and "U7-abcdef" in text
        assert done is not None and done.tokens_out > 0
        assert up.seen[-1].users == {7}

    run(go())


def test_gemini_429_is_retryable():
    async def go():
        _, client = upstream(gemini=Behaviour(fail_rate=1.0, fail_status=429))
        g = Gemini(client, "key", ["gemini-3.8-flash"], "http://up/gemini")
        (model,) = await g.models()
        with pytest.raises(UpstreamError) as e:
            await collect(g, model, MSGS)
        assert e.value.status == 429 and e.value.retryable

    run(go())


def test_openrouter_lists_only_free_models_with_vision_flags():
    async def go():
        _, client = upstream()
        o = OpenRouter(client, "key", [], "http://up/openrouter/api/v1", "Agora")
        models = {m.name: m for m in await o.models()}
        assert "paid/model" not in models
        assert models["meta-llama/llama-4-scout:free"].vision
        assert not models["deepseek/deepseek-chat:free"].vision
        text, done = await collect(o, models["deepseek/deepseek-chat:free"], MSGS)
        assert "deepseek" in text and done is not None

    run(go())


def test_openrouter_break_mid_answer_raises_after_words():
    async def go():
        _, client = upstream(openrouter=Behaviour(break_rate=1.0))
        o = OpenRouter(client, "key", ["deepseek/deepseek-chat:free"], "http://up/openrouter/api/v1", "Agora")
        (model,) = await o.models()
        got = []
        with pytest.raises(UpstreamError):
            async for ev in o.stream(model, MSGS, 256):
                if isinstance(ev, Delta):
                    got.append(ev.text)
        assert got, "some words arrived before the break"

    run(go())


def test_ollama_lists_local_models_and_streams_ndjson():
    async def go():
        _, client = upstream()
        o = Ollama(client, "http://up/ollama", [])
        models = {m.name: m for m in await o.models()}
        assert set(models) == {"llama3.2:3b", "llava:7b"}
        assert models["llava:7b"].vision and not models["llama3.2:3b"].vision
        text, done = await collect(o, models["llama3.2:3b"], MSGS)
        assert "llama3.2:3b" in text and done is not None

    run(go())


def test_images_reach_the_provider():
    async def go():
        up, client = upstream()
        g = Gemini(client, "key", ["gemini-3.8-flash"], "http://up/gemini")
        (model,) = await g.models()
        msgs = [ChatMessage("user", "what is this", images=[("image/png", b"\x89PNG\r\n\x1a\nxxxx")])]
        await collect(g, model, msgs)
        assert up.seen[-1].images == 1

    run(go())


def test_demo_works_offline():
    async def go():
        d = Demo(delay=0)
        (model,) = await d.models()
        text, done = await collect(d, model, MSGS)
        assert text and done is not None

    run(go())
