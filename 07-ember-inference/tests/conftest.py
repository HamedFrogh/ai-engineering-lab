import numpy as np
import pytest

from ember.model import CharTokenizer, Config, Model, init_params

CHARS = "abcdefghijklmnopqrstuvwxyz ."


def tiny(seed: int, dim: int = 32, layers: int = 2, heads: int = 2, ctx: int = 64) -> Model:
    cfg = Config(vocab=len(CHARS), ctx=ctx, dim=dim, heads=heads, layers=layers)
    p = init_params(cfg, seed)
    rng = np.random.default_rng(seed)
    for k in p:  # bigger weights than init, so the models have opinions and disagree with each other
        if p[k].ndim == 2:
            p[k] = (p[k] * 4 + rng.normal(0, 0.02, p[k].shape)).astype(np.float32)
    return Model(cfg, p, CharTokenizer(CHARS))


@pytest.fixture(scope="session")
def target():
    return tiny(1)


@pytest.fixture(scope="session")
def draft():
    return tiny(2, dim=16, layers=1)


def prompts(n: int, seed: int = 0, lo: int = 3, hi: int = 40) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    return [list(rng.integers(0, len(CHARS), rng.integers(lo, hi))) for _ in range(n)]
