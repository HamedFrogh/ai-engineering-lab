import numpy as np

from tempo import conformal as C


def test_cqr_margin_reaches_target_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    y = 10 + rng.normal(size=4000)
    lo, hi = np.full(4000, 9.5), np.full(4000, 10.5)  # far too narrow on purpose
    scale = np.ones(4000)
    m = C.cqr_margin(C.scores(lo[:2000], hi[:2000], y[:2000], scale[:2000]), alpha=0.1)
    lo2, hi2 = lo[2000:] - m, hi[2000:] + m
    cov = ((y[2000:] >= lo2) & (y[2000:] <= hi2)).mean()
    assert 0.88 <= cov <= 0.93


def test_lower_bound_at_zero_cannot_be_missed():
    s = C.scores(np.array([0.0, 0.0]), np.array([3.0, 3.0]), np.array([0.0, 5.0]), np.ones(2))
    assert s[0] == -3.0  # inside, scored only by the upper side
    assert s[1] == 2.0


def test_aci_widens_after_misses_and_narrows_after_hits():
    cal = np.linspace(-1, 1, 101)
    aci = C.ACI(cal, n_series=2, alpha=0.2, gamma=0.05)
    before = aci.margin(np.array([0, 1]))
    for _ in range(5):
        aci.update(np.array([0, 1]), np.array([True, False]))
    after = aci.margin(np.array([0, 1]))
    assert after[0] > before[0]
    assert after[1] < before[1]


def test_side_margins_fix_a_lopsided_interval():
    rng = np.random.default_rng(1)
    y = 10 + rng.normal(size=6000)
    lo, hi = np.full(6000, 7.0), np.full(6000, 10.2)  # far too low below, too tight above
    m = C.side_margins(lo[:3000], hi[:3000], y[:3000], np.ones(3000), alpha=0.2)
    assert m[0] < 0 < m[1]  # raise the lower bound, lift the upper bound
    lo2, hi2 = C.apply_sides(lo[3000:], hi[3000:], m, np.ones(3000))
    assert 0.08 <= (y[3000:] < lo2).mean() <= 0.12
    assert 0.08 <= (y[3000:] > hi2).mean() <= 0.12
