import numpy as np

from lift.simulate import FEATURES, customers, experiment


def test_four_kinds_of_customer_exist():
    c = customers(50_000, np.random.default_rng(1))
    u, gain = c.uplift, c.incremental_profit()
    assert (u < 0).mean() > 0.05  # sleeping dogs
    assert ((u < 0.02) & (c.p0 > 0.5)).mean() > 0.05  # sure things
    assert (gain > 0).mean() > 0.2  # persuadables worth a coupon
    assert ((c.p0 < 0.1) & (np.abs(u) < 0.02)).mean() > 0.02  # lost causes
    assert c.x.shape == (50_000, len(FEATURES))


def test_profit_accounting():
    c = customers(1_000, np.random.default_rng(2))
    n = len(c.p0)
    assert np.allclose(c.profit(np.ones(n, bool)) - c.profit(np.zeros(n, bool)), c.incremental_profit())


def test_experiment_is_randomised_and_reproducible():
    a = experiment(10_000, np.random.default_rng(4))
    b = experiment(10_000, np.random.default_rng(4))
    assert np.array_equal(a["y"], b["y"]) and abs(a["t"].mean() - 0.5) < 0.02
