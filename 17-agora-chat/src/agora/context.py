"""Turn a conversation into what one model call sees: the system prompt, as much recent history as fits,
attached documents as text, and images where the model can see them."""

from __future__ import annotations

from dataclasses import dataclass, field

from .providers.base import ChatMessage

IMAGE_TOKENS = 300  # a rough cost per image; providers charge a few hundred tokens each
IMAGE_TURNS = 2  # only the newest user turns carry their images, to keep requests small


def estimate(text: str) -> int:
    """About 4 characters per token for English, fewer for other scripts; good enough to budget."""
    return len(text) // 3 + 1


@dataclass
class Turn:
    role: str
    text: str
    files: list[tuple[str, str]] = field(default_factory=list)  # (name, extracted text)
    images: list[tuple[str, bytes]] = field(default_factory=list)


def message_text(turn: Turn) -> str:
    if not turn.files:
        return turn.text
    parts = [turn.text] if turn.text else []
    for name, text in turn.files:
        safe = name.replace('"', "'").replace("<", "(").replace(">", ")")
        parts.append(f'<file name="{safe}">\n{text}\n</file>')
    return "\n\n".join(parts)


def build(system: str, turns: list[Turn], budget: int, vision: bool) -> tuple[list[ChatMessage], int, int]:
    """Return (messages, estimated tokens, turns dropped). The newest turn is always kept, cut if needed."""
    out: list[ChatMessage] = []
    used = estimate(system)
    user_turns_seen = 0
    dropped = 0
    for i, turn in enumerate(reversed(turns)):
        text = message_text(turn)
        images = []
        if turn.role == "user":
            user_turns_seen += 1
            if vision and user_turns_seen <= IMAGE_TURNS:
                images = turn.images
            elif turn.images:
                text = f"{text}\n\n[{len(turn.images)} image(s) attached earlier]".strip()
        cost = estimate(text) + IMAGE_TOKENS * len(images)
        if used + cost > budget:
            if i == 0:
                room = max(0, budget - used - IMAGE_TOKENS * len(images)) * 3
                text = text[:room] + "\n\n[cut to fit the model's limit]"
                out.append(ChatMessage(turn.role, text, images))
                used = budget
            dropped = len(turns) - len(out)
            break
        out.append(ChatMessage(turn.role, text, images))
        used += cost
    out.reverse()
    while out and out[0].role == "assistant":  # a history should start with the person speaking
        out.pop(0)
        dropped += 1
    return [ChatMessage("system", system), *out], used, dropped
