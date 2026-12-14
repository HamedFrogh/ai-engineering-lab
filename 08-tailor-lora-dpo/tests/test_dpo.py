import numpy as np
import pytest

from tailor import dpo as D
from tailor import lora as L
from tailor.model import Config, init_params

CFG = Config(vocab=11, ctx=16, dim=16, heads=2, layers=1)


def test_reward_counts_warm_minus_dark_words():
    assert D.reward("O sweet love, my gentle friend") == 4
    assert D.reward("death and blood and woe") == -3
    assert D.reward("Lovely day") == 0  # whole words only


def test_dpo_loss_is_log2_at_start_and_gradients_match():
    p = {k: v.astype(np.float64) for k, v in init_params(CFG, 1).items()}
    lc = L.LoRAConfig(rank=2, alpha=4.0)
    ad = {k: v.astype(np.float64) for k, v in L.init_adapter(p, lc, 2).items()}
    rng = np.random.default_rng(3)
    x, y = rng.integers(0, 11, (4, 6)), rng.integers(0, 11, (4, 6))
    w = (rng.random((4, 6)) > 0.4).astype(float)
    loss0, z0, _ = D.loss_and_grads(p, ad, lc, CFG, x, y, w, 0.5)
    assert loss0 == pytest.approx(np.log(2)) and np.allclose(z0, 0)  # B = 0, so policy == reference
    for k in ad:
        if k.endswith(".B"):
            ad[k] = rng.normal(0, 0.1, ad[k].shape)
    _, _, g = D.loss_and_grads(p, ad, lc, CFG, x, y, w, 0.5)
    for key in ("l0.wo.A", "l0.w1.B"):
        a1 = {k: v.copy() for k, v in ad.items()}
        a2 = {k: v.copy() for k, v in ad.items()}
        a1[key][0, 1] += 1e-5
        a2[key][0, 1] -= 1e-5
        num = (
            D.loss_and_grads(p, a1, lc, CFG, x, y, w, 0.5)[0] - D.loss_and_grads(p, a2, lc, CFG, x, y, w, 0.5)[0]
        ) / 2e-5
        assert num == pytest.approx(g[key][0, 1], rel=1e-4, abs=1e-9)


def test_diversity_falls_when_text_repeats():
    assert D.diversity(["love love love love"]) == 0.25
    assert D.diversity(["the quick brown fox"]) == 1.0
