"""Turning logits into a token. One uniform draw per sampled token, so runs are reproducible."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SamplingParams:
    max_tokens: int = 64
    temperature: float = 0.0  # 0 means greedy
    top_k: int = 0  # 0 means the whole vocabulary
    seed: int = 0


def probs(logits: np.ndarray, sp: SamplingParams) -> np.ndarray:
    """The distribution a token is drawn from. Greedy is a one-hot on the arg max."""
    logits = np.asarray(logits, dtype=np.float64)
    if sp.temperature <= 0:
        p = np.zeros_like(logits)
        p[int(np.argmax(logits))] = 1.0
        return p
    z = logits / sp.temperature
    if 0 < sp.top_k < len(z):
        cut = np.partition(z, -sp.top_k)[-sp.top_k]
        z = np.where(z >= cut, z, -np.inf)
    z = np.exp(z - z.max())
    return z / z.sum()


def draw(p: np.ndarray, rng: np.random.Generator) -> int:
    c = np.cumsum(p)
    return int(min(np.searchsorted(c, rng.random() * c[-1], side="right"), len(p) - 1))


def sample(logits: np.ndarray, sp: SamplingParams, rng: np.random.Generator) -> int:
    if sp.temperature <= 0:
        return int(np.argmax(logits))
    return draw(probs(logits, sp), rng)
