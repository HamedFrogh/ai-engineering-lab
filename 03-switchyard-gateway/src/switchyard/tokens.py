"""Token estimates.

Providers report real token counts and those are what Switchyard bills. Before a call it only has the
prompt, so it estimates (about 4 characters per token for English) to enforce limits and reserve budget.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from .types import ChatMessage

PER_MESSAGE_OVERHEAD = 4
PER_REQUEST_OVERHEAD = 2


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def estimate_messages(messages: Iterable[ChatMessage]) -> int:
    return PER_REQUEST_OVERHEAD + sum(estimate_tokens(m.content) + PER_MESSAGE_OVERHEAD for m in messages)


def cost_usd(input_tokens: int, output_tokens: int, input_per_mtok: float, output_per_mtok: float) -> float:
    return (input_tokens * input_per_mtok + output_tokens * output_per_mtok) / 1_000_000
