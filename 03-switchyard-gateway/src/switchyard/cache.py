"""Response cache with two layers, both scoped to one tenant and one route.

1. Exact: the same messages and parameters, byte for byte.
2. Normalized: the same conversation, with a last question that differs only in case, punctuation,
   contractions, filler words ("please", "can you tell me") or plurals.

The normalized layer is deliberately conservative. Embedding-based "semantic" caches catch more
paraphrases but can serve the answer to "capital of Spain" for "capital of France". Here two questions
match only when their content words, numbers, negations and word order are all the same, so
"5 km to miles" never matches "50 km to miles" and "is Python faster than Java" never matches
"is Java faster than Python".
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .clock import Clock
from .types import ChatMessage, Completion

CONTRACTIONS = {
    "what's": "what is",
    "whats": "what is",
    "who's": "who is",
    "where's": "where is",
    "how's": "how is",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "can't": "can not",
    "cannot": "can not",
    "won't": "will not",
    "shouldn't": "should not",
    "i'm": "i am",
    "you're": "you are",
    "i'd": "i would",
    "let's": "let us",
}

# Words that carry no meaning for matching. Question words, negations and prepositions that
# change meaning ("to", "from") are kept on purpose.
FILLER = frozenset(
    """
    a an the is are was were be been am do does did please kindly can could would will shall you
    your me my i we us our tell give show quick question hey hi hello thanks thank just briefly
    quickly let know about some any really actually basically exactly simply
    """.split()  # noqa: SIM905
)
NEGATIONS = frozenset({"not", "no", "never", "without", "none", "nor"})
TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+(?:'[a-z]+)?")


def _stem(word: str) -> str:
    if word.isdigit() or len(word) <= 3 or word in NEGATIONS:
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def signature(text: str) -> tuple[str, ...]:
    """The ordered content words of a question. Two questions match only if this is identical."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    tokens: list[str] = []
    for raw in TOKEN.findall(text):
        tokens.extend(CONTRACTIONS.get(raw, raw).split())
    out = []
    for token in tokens:
        token = token.replace("'", "")
        if token in FILLER:
            continue
        out.append(_stem(token.replace(",", "")))
    # "What is the capital of France?" and "Tell me the capital of France" ask the same thing.
    if len(out) > 1 and out[0] == "what":
        out = out[1:]
    return tuple(out)


def _digest(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass
class CacheEntry:
    completion: Completion
    created: float
    tag: dict[str, Any] = field(default_factory=dict)  # who produced it (used by the benchmark to audit hits)


class ResponseCache:
    def __init__(self, clock: Clock, ttl_s: float = 3600.0, max_entries: int = 5000, normalized: bool = True) -> None:
        self.clock = clock
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self.normalized = normalized
        self._exact: OrderedDict[str, CacheEntry] = OrderedDict()
        self._norm: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def keys(namespace: str, messages: Sequence[ChatMessage], params: dict[str, Any]) -> tuple[str, str | None]:
        convo = [[m.role, m.content] for m in messages]
        exact = _digest(["exact", namespace, params, convo])
        last = messages[-1]
        if last.role != "user":
            return exact, None
        sig = signature(last.content)
        if not sig:
            return exact, None
        return exact, _digest(["norm", namespace, params, convo[:-1], list(sig)])

    def _fresh(self, store: OrderedDict[str, CacheEntry], key: str | None) -> CacheEntry | None:
        if key is None or key not in store:
            return None
        entry = store[key]
        age = self.clock.time() - entry.created
        if age > self.ttl_s:
            del store[key]
            return None
        if age < 0:
            # Only possible on simulated time: the answer was produced after this request started, so
            # in real life the two requests would have overlapped and both missed.
            return None
        store.move_to_end(key)
        return entry

    def get(
        self, namespace: str, messages: Sequence[ChatMessage], params: dict[str, Any]
    ) -> tuple[CacheEntry | None, str]:
        exact_key, norm_key = self.keys(namespace, messages, params)
        with self._lock:
            entry = self._fresh(self._exact, exact_key)
            if entry:
                return entry, "exact"
            if self.normalized:
                entry = self._fresh(self._norm, norm_key)
                if entry:
                    return entry, "normalized"
        return None, "miss"

    def put(
        self,
        namespace: str,
        messages: Sequence[ChatMessage],
        params: dict[str, Any],
        completion: Completion,
        tag: dict[str, Any] | None = None,
    ) -> None:
        exact_key, norm_key = self.keys(namespace, messages, params)
        entry = CacheEntry(completion=completion, created=self.clock.time(), tag=tag or {})
        with self._lock:
            for store, key in ((self._exact, exact_key), (self._norm, norm_key if self.normalized else None)):
                if key is None:
                    continue
                store[key] = entry
                store.move_to_end(key)
                while len(store) > self.max_entries:
                    store.popitem(last=False)

    def __len__(self) -> int:
        return len(self._exact)
