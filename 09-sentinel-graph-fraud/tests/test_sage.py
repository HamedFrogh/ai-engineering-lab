import numpy as np
import pytest
import scipy.sparse as sp

from sentinel import graph as G
from sentinel import sage as S


def _toy(n=30, d=5, seed=0):
    rng = np.random.default_rng(seed)
    ops = {}
    for r in S.RELS:
        a = sp.random(n, n, density=0.15, random_state=seed + len(r), format="csr")
        a = ((a + a.T) > 0).astype(float)
        a.setdiag(0)
        a.eliminate_zeros()
        ops[r] = G.mean_operator(a.tocsr())
    return rng.normal(size=(n, d)), ops, (rng.random(n) < 0.3).astype(float), rng.random(n) + 0.5


def test_backward_matches_finite_differences():
    x, ops, y, w = _toy()
    cfg = S.SageConfig(hidden=6, dropout=0.0)
    p = S.init(x.shape[1], cfg)
    logit, h, cache = S.forward(p, ops, x, cfg)
    _, dlogit = S.bce(logit, y, w)
    g = S.backward(p, ops, cfg, cache, h, dlogit)
    for key in ("l0.self", "l0.device", "l1.transfer", "l1.b", "out.w"):
        idx = (0,) if p[key].ndim == 1 else (1, 2) if p[key].shape[1] > 2 else (1, 0)
        p1 = {k: v.copy() for k, v in p.items()}
        p2 = {k: v.copy() for k, v in p.items()}
        p1[key][idx] += 1e-6
        p2[key][idx] -= 1e-6
        num = (S.bce(S.forward(p1, ops, x, cfg)[0], y, w)[0] - S.bce(S.forward(p2, ops, x, cfg)[0], y, w)[0]) / 2e-6
        assert num == pytest.approx(g[key][idx], rel=1e-5, abs=1e-9)


def test_neighbours_change_the_score_but_strangers_do_not():
    x, ops, _, _ = _toy()
    cfg = S.SageConfig(hidden=8, dropout=0.0)
    p = S.init(x.shape[1], cfg)
    base = S.predict(p, ops, x, cfg)
    node = 0
    nb = ops["device"][node].indices
    far = [
        i
        for i in range(len(x))
        if i != node
        and ops["device"][node, i] == 0
        and ops["transfer"][node, i] == 0
        and (
            ops["device"] @ ops["device"]
            + ops["transfer"] @ ops["transfer"]
            + ops["device"] @ ops["transfer"]
            + ops["transfer"] @ ops["device"]
        )[node, i]
        == 0
    ]
    if len(nb):
        x2 = x.copy()
        x2[nb[0]] += 3
        assert not np.isclose(S.predict(p, ops, x2, cfg)[node], base[node])
    if far:
        x3 = x.copy()
        x3[far[0]] += 3  # more than two hops away: a 2-layer model cannot see it
        assert np.isclose(S.predict(p, ops, x3, cfg)[node], base[node])


def test_mean_operator_rows_sum_to_one_or_zero():
    a = sp.csr_matrix(np.array([[0, 1, 1], [1, 0, 0], [0, 0, 0]], float))
    m = G.mean_operator(a)
    np.testing.assert_allclose(np.asarray(m.sum(1)).ravel(), [1, 1, 0])
