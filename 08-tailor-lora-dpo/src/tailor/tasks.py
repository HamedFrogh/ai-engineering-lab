"""Three small text tasks the Shakespeare model has never seen, built from words in the corpus.

    upper: night   ->  NIGHT
    reverse: night ->  thgin
    drop: night    ->  nght      (remove the vowels)

Train and test words are disjoint, so test accuracy measures whether the skill generalises, not recall.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data" / "tinyshakespeare.txt"
TASKS = ("upper", "reverse", "drop")


def answer(task: str, w: str) -> str:
    if task == "upper":
        return w.upper()
    if task == "reverse":
        return w[::-1]
    if task == "drop":
        return re.sub("[aeiou]", "", w)
    raise ValueError(task)


def words(seed: int = 0) -> tuple[list[str], list[str]]:
    text = DATA.read_text()
    ws = sorted({w for w in re.findall(r"[a-z]+", text) if 3 <= len(w) <= 7 and re.search("[aeiou]", w)})
    rng = np.random.default_rng(seed)
    rng.shuffle(ws)
    cut = len(ws) // 5
    return ws[cut:], ws[:cut]  # train, test


def prompt(task: str, w: str) -> str:
    return f"{task}: {w}\n"


def examples(task: str, ws: list[str]) -> list[tuple[str, str]]:
    return [(prompt(task, w), answer(task, w) + "\n") for w in ws]


def batch(tok, pairs: list[tuple[str, str]], rng, size: int):
    """Token ids, next-token targets and a weight that is 1 only on answer tokens."""
    pick = [pairs[i] for i in rng.integers(0, len(pairs), size)]
    seqs = [(tok.encode(p), tok.encode(a)) for p, a in pick]
    t = max(len(p) + len(a) for p, a in seqs) - 1
    x = np.zeros((size, t), np.int64)
    y = np.zeros((size, t), np.int64)
    w = np.zeros((size, t), np.float32)
    for i, (p, a) in enumerate(seqs):
        s = p + a
        x[i, : len(s) - 1] = s[:-1]
        y[i, : len(s) - 1] = s[1:]
        w[i, len(p) - 1 : len(s) - 1] = 1
    return x, y, w
