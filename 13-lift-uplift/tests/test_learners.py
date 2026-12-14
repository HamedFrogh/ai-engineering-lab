import numpy as np
import pytest

from lift import evaluate as ev
from lift.learners import LEARNERS, ate_estimates, fit
from lift.simulate import customers, observational


@pytest.fixture(scope="module")
def models(pilot):
    c = pilot["c"]
    return {n: fit(n, c.x, pilot["t"], pilot["y"], pilot["e"], seed=1) for n in LEARNERS}


def test_uplift_learners_find_the_true_effects_and_the_response_model_does_not(models):
    c = customers(8_000, np.random.default_rng(9))
    corr = {}
    for name, m in models.items():
        tau, p0, p1 = m.predict(c.x)
        assert tau.shape == (len(c.p0),) and np.all((p0 >= 0) & (p0 <= 1)) and np.all((p1 >= 0) & (p1 <= 1))
        corr[name] = np.corrcoef(tau, c.uplift)[0, 1]
    for name in LEARNERS[1:]:
        assert corr[name] > 0.6, (name, corr)
        assert corr[name] > corr["response"] + 0.2


def test_unknown_learner_is_rejected(pilot):
    with pytest.raises(ValueError):
        fit("magic", pilot["c"].x, pilot["t"], pilot["y"], pilot["e"])


def test_qini_of_a_perfect_ranking_beats_random_and_random_is_near_zero(pilot):
    t, y, c = pilot["t"], pilot["y"], pilot["c"]
    good = ev.qini(c.uplift, t, y)["qini"]
    rnd = ev.qini(np.random.default_rng(0).random(len(y)), t, y)["qini"]
    assert good > 0.005 and abs(rnd) < good / 3
    curve = ev.qini(c.uplift, t, y)
    assert curve["fraction"][0] == 0 and curve["fraction"][-1] == 1 and curve["incremental"][0] == 0


def test_off_policy_value_matches_the_truth_for_simple_rules(pilot):
    c, t, y, e = pilot["c"], pilot["t"], pilot["y"], pilot["e"]
    n = len(y)
    for treat in (np.zeros(n, bool), np.ones(n, bool), c.incremental_profit() > 0):
        est = ev.realised_profit(treat, t, y, c.basket, e)
        true = c.profit(treat).mean()
        assert abs(est - true) < 0.35, (est, true)


def test_decile_calibration_on_true_effects_is_monotone(pilot):
    cal = ev.decile_calibration(pilot["c"].uplift, pilot["t"], pilot["y"])
    assert cal["spearman"] > 0.8 and len(cal["predicted"]) == 10


def test_in_a_randomised_test_every_estimator_is_unbiased(pilot):
    est = ate_estimates(pilot["c"].x, pilot["t"], pilot["y"], pilot["e"])
    true = pilot["c"].uplift.mean()
    for v in est.values():
        assert abs(v["ate"] - true) < 3.5 * v["se"]


def test_biased_targeting_fools_the_naive_estimate_but_not_dr():
    obs = observational(20_000, np.random.default_rng(3))
    from lift.learners import estimate_propensity

    e = estimate_propensity(obs["c"].x, obs["t"])
    est = ate_estimates(obs["c"].x, obs["t"], obs["y"], e)
    true = obs["c"].uplift.mean()
    assert est["naive"]["ate"] - true > 5 * est["naive"]["se"]
    assert abs(est["dr"]["ate"] - true) < 3.5 * est["dr"]["se"]
