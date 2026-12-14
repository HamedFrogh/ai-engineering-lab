import numpy as np
import pytest

from tailor import lora as L
from tailor.model import Config, backward, forward, init_params

CFG = Config(vocab=11, ctx=16, dim=16, heads=2, layers=1)


def _setup(seed=1):
    p = {k: v.astype(np.float64) for k, v in init_params(CFG, seed).items()}
    lc = L.LoRAConfig(rank=2, alpha=4.0)
    ad = {k: v.astype(np.float64) for k, v in L.init_adapter(p, lc, 2).items()}
    rng = np.random.default_rng(3)
    for k in ad:
        if k.endswith(".B"):
            ad[k] = rng.normal(0, 0.1, ad[k].shape)
    return p, lc, ad, rng


def test_fresh_adapter_changes_nothing():
    p = init_params(CFG, 0)
    lc = L.LoRAConfig(rank=4)
    merged = L.merge(p, L.init_adapter(p, lc), lc)
    for k in p:
        np.testing.assert_array_equal(merged[k], p[k])


def test_adapter_gradients_match_finite_differences():
    p, lc, ad, rng = _setup()
    x, y = rng.integers(0, 11, (2, 6)), rng.integers(0, 11, (2, 6))
    w = rng.random((2, 6))

    def loss(a):
        return forward(L.merge(p, a, lc), CFG, x, y, w)[1]

    _, _, cache = forward(L.merge(p, ad, lc), CFG, x, y, w)
    g = L.adapter_grads(backward(L.merge(p, ad, lc), CFG, cache), ad, lc)
    for key in ("l0.wqkv.A", "l0.wo.B", "l0.w1.A", "l0.w2.B"):
        for idx in [(0, 0), (1, 1)]:
            a1 = {k: v.copy() for k, v in ad.items()}
            a2 = {k: v.copy() for k, v in ad.items()}
            a1[key][idx] += 1e-5
            a2[key][idx] -= 1e-5
            num = (loss(a1) - loss(a2)) / 2e-5
            assert num == pytest.approx(g[key][idx], rel=1e-4, abs=1e-8)


def test_only_answer_tokens_count():
    p, _, _, rng = _setup()
    x, y = rng.integers(0, 11, (1, 6)), rng.integers(0, 11, (1, 6))
    w = np.array([[0, 0, 0, 1, 1, 1]], float)
    _, l1, _ = forward(p, CFG, x, y, w)
    y2 = y.copy()
    y2[0, :3] = (y2[0, :3] + 1) % 11  # change targets the weight ignores
    _, l2, _ = forward(p, CFG, x, y2, w)
    assert l1 == pytest.approx(l2)


def test_int8_roundtrip_is_close_and_small():
    p = init_params(Config(vocab=11, ctx=16, dim=32, heads=2, layers=2), 0)
    q = L.quantize(p)
    d = L.dequantize(q)
    assert set(d) == set(p)
    for k, v in p.items():
        assert np.abs(d[k] - v).max() <= np.abs(v).max() / 127 + 1e-7
    assert L.nbytes(q) < 0.45 * L.nbytes(p)


def test_save_and_load(tmp_path):
    p = init_params(CFG, 0)
    lc = L.LoRAConfig(rank=3, alpha=6.0, targets=("wo", "w2"))
    ad = L.init_adapter(p, lc, 5)
    L.save_adapter(tmp_path / "a.npz", ad, lc, {"task": "x"})
    ad2, lc2, meta = L.load_adapter(tmp_path / "a.npz")
    assert lc2 == lc and meta == {"task": "x"}
    assert set(ad2) == set(ad) == {"l0.wo.A", "l0.wo.B", "l0.w2.A", "l0.w2.B"}
