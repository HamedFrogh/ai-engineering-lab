"""Small, dependency-free text helpers shared by retrieval, answering and evaluation."""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+(?:['’][a-z]+)?")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n+")

STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before being below
    between both but by can could did do does doing down during each few for from further had has have
    having he her here hers herself him himself his how i if in into is it its itself just me more most
    my myself no nor not now of off on once only or other our ours ourselves out over own same she should
    so some such than that the their theirs them themselves then there these they this those through to
    too under until up very was we were what when where which while who whom why will with would you
    your yours yourself yourselves also get got may might must shall us via per within without
    """.split()
)


# Words that frame a question but rarely appear in the documents that answer it
# ("how long does access last" is answered by "access expires after 8 hours").
QUESTION_WORDS = frozenset(
    """
    much many long often quickly soon count counts last lasts happen happens mean means kind type
    recommend recommended maximum minimum allowed need needs exactly anyone someone something tell
    know please way ways thing things
    """.split()
)


def _stem(token: str) -> str:
    """A deliberately light stemmer: folds plurals and a few verb endings.

    It is not Porter; it only needs to make "deploys", "deploying" and "deployed" meet.
    """
    if len(token) <= 3 or token.isdigit():
        return token
    for suffix, keep in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "s" and token.endswith("ss"):
                break
            token = token[: -len(suffix)] + keep
            break
    # Drop a final "e" so "page", "paged" and "paging" all become "pag".
    if len(token) >= 4 and token.endswith("e"):
        token = token[:-1]
    return token


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    tokens = (t.replace("’", "'").split("'")[0] for t in _WORD.findall(text.lower()))
    return [_stem(t) for t in tokens if t and (keep_stopwords or t not in STOPWORDS)]


def query_terms(text: str) -> list[str]:
    """Content terms of a question: tokens minus stopwords and question-framing words."""
    words = [w for w in _WORD.findall(text.lower()) if w not in QUESTION_WORDS]
    return tokenize(" ".join(words))


_LIST_MARKER = re.compile(r"^(?:\(?\d{1,3}[.)]|[-*•])$")


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENTENCE.split(text) if s and s.strip()]
    merged: list[str] = []
    carry = ""
    for part in parts:
        if _LIST_MARKER.match(part):  # "1." split off from its list item
            carry = f"{carry} {part}".strip()
            continue
        merged.append(f"{carry} {part}".strip() if carry else part)
        carry = ""
    if carry:
        merged.append(carry)
    return merged


_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def find_citations(text: str) -> list[int]:
    """Return citation numbers in order of first appearance. Handles [1] and [1, 2]."""
    seen: list[int] = []
    for group in _CITATION.findall(text):
        for part in group.split(","):
            number = int(part)
            if number not in seen:
                seen.append(number)
    return seen


def strip_citations(text: str) -> str:
    return " ".join(_CITATION.sub("", text).split())
