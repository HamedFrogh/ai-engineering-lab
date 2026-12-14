"""Offline ranking metrics against each user's held-out watches."""

from __future__ import annotations

import numpy as np


def recall_at_k(recs: np.ndarray, truth: list[set[int]], k: int) -> float:
    return float(np.mean([len(set(r[:k]) & t) / min(len(t), k) for r, t in zip(recs, truth, strict=True) if t]))


def ndcg_at_k(recs: np.ndarray, truth: list[set[int]], k: int) -> float:
    disc = 1 / np.log2(np.arange(k) + 2)
    out = []
    for r, t in zip(recs, truth, strict=True):
        if not t:
            continue
        gains = np.array([1.0 if i in t else 0.0 for i in r[:k]])
        ideal = disc[: min(len(t), k)].sum()
        out.append(float((gains * disc[: len(gains)]).sum() / ideal))
    return float(np.mean(out))


def coverage(recs: np.ndarray, n_items: int, k: int) -> float:
    """Share of the catalogue that appears in anyone's top k."""
    return len(np.unique(recs[:, :k])) / n_items


def novelty(recs: np.ndarray, counts: np.ndarray, k: int) -> float:
    """Mean self-information of recommended items: higher means less obvious picks."""
    p = (counts + 1) / (counts.sum() + len(counts))
    return float(np.mean(-np.log2(p[recs[:, :k]])))


def truth_sets(users: np.ndarray, items: np.ndarray, n_users: int) -> list[set[int]]:
    out: list[set[int]] = [set() for _ in range(n_users)]
    for u, i in zip(users, items, strict=True):
        out[u].add(int(i))
    return out
