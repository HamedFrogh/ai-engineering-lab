"""Okapi BM25 over pre-tokenized chunks. Pure Python, serializable to JSON."""

from __future__ import annotations

import math
from collections import Counter


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_lens: list[int] = []
        self.avg_len = 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.idf: dict[str, float] = {}

    @property
    def size(self) -> int:
        return len(self.doc_lens)

    def fit(self, docs: list[list[str]]) -> BM25:
        self.doc_lens = [len(d) for d in docs]
        self.avg_len = (sum(self.doc_lens) / len(docs)) if docs else 0.0
        postings: dict[str, list[tuple[int, int]]] = {}
        for idx, tokens in enumerate(docs):
            for term, tf in Counter(tokens).items():
                postings.setdefault(term, []).append((idx, tf))
        self.postings = postings
        n = len(docs)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in postings.items()}
        return self

    def max_idf(self) -> float:
        n = max(self.size, 1)
        return math.log(1 + (n + 0.5) / 0.5)

    def term_idf(self, term: str) -> float:
        """IDF of a term; unseen terms get the maximum, since they are the most specific."""
        return self.idf.get(term, self.max_idf())

    def scores(self, query: list[str]) -> dict[int, float]:
        result: dict[int, float] = {}
        if not self.doc_lens:
            return result
        for term in set(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, tf in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.doc_lens[idx] / (self.avg_len or 1))
                result[idx] = result.get(idx, 0.0) + idf * tf * (self.k1 + 1) / (tf + norm)
        return result

    def top(self, query: list[str], k: int) -> list[tuple[int, float]]:
        ranked = sorted(self.scores(query).items(), key=lambda item: (-item[1], item[0]))
        return ranked[:k]

    def to_dict(self) -> dict:
        return {
            "k1": self.k1,
            "b": self.b,
            "doc_lens": self.doc_lens,
            "postings": {t: [list(p) for p in ps] for t, ps in self.postings.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> BM25:
        bm25 = cls(k1=data["k1"], b=data["b"])
        bm25.doc_lens = data["doc_lens"]
        bm25.avg_len = (sum(bm25.doc_lens) / len(bm25.doc_lens)) if bm25.doc_lens else 0.0
        bm25.postings = {t: [(int(i), int(tf)) for i, tf in ps] for t, ps in data["postings"].items()}
        n = bm25.size
        bm25.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in bm25.postings.items()}
        return bm25
