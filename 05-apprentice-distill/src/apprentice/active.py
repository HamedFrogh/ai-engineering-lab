"""Active learning: spend the labelling budget on the messages the student is least sure about."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import student as st
from .teacher import Teacher


@dataclass
class Round:
    labels: int
    accuracy: float


def margin(probs: np.ndarray) -> np.ndarray:
    top2 = np.sort(probs, axis=1)[:, -2:]
    return top2[:, 1] - top2[:, 0]


def learn(
    pool: list[str],
    teacher: Teacher,
    budget: int,
    step: int,
    strategy: str,
    evaluate: Callable[[st.Student], float],
    seed: int = 0,
) -> tuple[st.Student, list[Round], list[str], list[str]]:
    """Grow a labelled set from ``pool`` in steps, retraining each time.

    strategy "random" labels a random batch; "uncertainty" labels the batch with the smallest margin
    between the student's top two classes (half of it) plus a random half, which keeps the set
    representative while still focusing on the confusing cases.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pool))
    chosen: list[int] = list(order[:step])
    remaining = np.ones(len(pool), dtype=bool)
    remaining[chosen] = False
    texts = [pool[i] for i in chosen]
    labels = teacher.label(texts)
    model = st.train(texts, labels)
    curve = [Round(len(texts), evaluate(model))]
    while len(texts) < budget:
        idx = np.nonzero(remaining)[0]
        n = min(step, budget - len(texts))
        if strategy == "uncertainty":
            probs = model.proba([pool[i] for i in idx])
            by_margin = idx[np.argsort(margin(probs))]
            picked = list(by_margin[: n // 2])
            rest = np.setdiff1d(idx, picked)
            picked += list(rng.choice(rest, size=n - len(picked), replace=False))
        else:
            picked = list(rng.choice(idx, size=n, replace=False))
        remaining[picked] = False
        new = [pool[i] for i in picked]
        texts += new
        labels += teacher.label(new)
        model = st.train(texts, labels)
        curve.append(Round(len(texts), evaluate(model)))
    return model, curve, texts, labels
