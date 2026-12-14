import numpy as np

from sentinel import metrics as M
from sentinel.simulate import FEATURES, simulate


def test_simulation_is_seeded_and_has_the_intended_shape():
    a, b = simulate(n_users=2000, n_rings=12, seed=3), simulate(n_users=2000, n_rings=12, seed=3)
    np.testing.assert_array_equal(a.X, b.X)
    assert a.X.shape == (a.n, len(FEATURES))
    assert 0.02 < a.is_fraud.mean() < 0.08
    assert a.camouflaged[a.is_fraud == 0].sum() == 0
    # camouflaged members look like ordinary users on the loud signals
    night = FEATURES.index("night_share")
    normal = a.X[a.is_fraud == 0, night].mean()
    assert abs(a.X[a.camouflaged == 1, night].mean() - normal) < 0.05
    loud = (a.is_fraud == 1) & (a.camouflaged == 0)
    assert a.X[loud, night].mean() > normal + 0.15


def test_metrics_on_known_rankings():
    y = np.array([1, 0, 1, 0, 0])
    perfect = np.array([0.9, 0.1, 0.8, 0.2, 0.3])
    assert M.pr_auc(y, perfect) == 1.0
    assert M.recall_at_review_budget(y, perfect, 2) == 1.0
    worst = -perfect
    assert M.pr_auc(y, worst) < 0.5
    assert M.recall_at_fpr(y, perfect, 0.0) == 1.0
