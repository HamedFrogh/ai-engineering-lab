"""An offline stand-in model, so the site can be tried (and tested) with no keys. It says what it is."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from .base import ChatMessage, Delta, Done, Model, Provider


class Demo(Provider):
    name = "demo"

    def __init__(self, client=None, delay: float = 0.01):
        super().__init__(client)
        self.delay = delay

    async def models(self) -> list[Model]:
        return [Model("demo:echo", "demo", "echo", "Demo (offline, no AI)", vision=True, context=8_000)]

    @staticmethod
    def answer(messages: list[ChatMessage]) -> str:
        last = next((m for m in reversed(messages) if m.role == "user"), ChatMessage("user", ""))
        turns = sum(1 for m in messages if m.role == "user")
        lines = [
            "This is the **demo model**: no AI is connected, so I only repeat what I got.",
            "",
            f"- Your message has {len(last.text.split())} words; this chat has {turns} of your messages so far.",
        ]
        if last.images:
            lines.append(f"- You attached {len(last.images)} image(s).")
        lines += ["", "Your message, as a quote:", "", *[f"> {line}" for line in last.text.splitlines() or [""]]]
        lines += ["", "Add a free `GEMINI_API_KEY` or `OPENROUTER_API_KEY` to get real answers."]
        return "\n".join(lines)

    async def stream(self, model: Model, messages: list[ChatMessage], max_tokens: int) -> AsyncIterator[Delta | Done]:
        text = self.answer(messages)
        words = text.split(" ")
        for i, w in enumerate(words):
            yield Delta(w if i == len(words) - 1 else w + " ")
            if self.delay:
                await asyncio.sleep(self.delay)
        yield Done(None, None, "stop")
