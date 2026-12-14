"""An online A/B test against the simulated users, analysed the way an experimentation platform would.

- Users are split 50/50 at random. Control gets the ALS slate, treatment gets the re-ranked slate.
- The metric is clicks per user over a few sessions. Clicks come from the world's click model,
  which includes position bias, so the order of a slate matters and not just its contents.
- **CUPED** (Deng et al. 2013) uses each user's clicks in the week *before* the test, when everyone
  saw the control slate, to remove variance that has nothing to do with the treatment. Same test,
  same users, a narrower confidence interval.
- **A/A check**: split users who all got the control slate hundreds of times. A correct test calls
  about 5% of those splits significant at p < 0.05; many more would mean the analysis is broken.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

from .world import World


def simulate_clicks(world: World, users: np.ndarray, slates: np.ndarray, sessions: int, rng) -> np.ndarray:
    p = world.click_probs(users, slates)
    return (rng.random((sessions, *p.shape)) < p[None]).sum(axis=(0, 2)).astype(np.float64)


@dataclass
class Comparison:
    control_mean: float
    treatment_mean: float
    lift: float  # relative
    ci_low: float  # relative lift, 95%
    ci_high: float
    p_value: float
    users_per_arm_for_80pct_power: int

    def as_dict(self) -> dict:
        return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def compare(y_c: np.ndarray, y_t: np.ndarray, effect: float | None = None) -> Comparison:
    """Two-sided z-test on the difference in means; power is computed for ``effect`` (default: observed)."""
    mc, mt = y_c.mean(), y_t.mean()
    se = np.sqrt(y_c.var(ddof=1) / len(y_c) + y_t.var(ddof=1) / len(y_t))
    diff = mt - mc
    p = 2 * stats.norm.sf(abs(diff) / se)
    pooled_var = (y_c.var(ddof=1) + y_t.var(ddof=1)) / 2
    eff = diff if effect is None else effect
    need = int(np.ceil(2 * (stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) ** 2 * pooled_var / eff**2)) if eff else 0
    return Comparison(
        float(mc), float(mt), float(diff / mc), float((diff - 1.96 * se) / mc), float((diff + 1.96 * se) / mc),
        float(p), need,
    )  # fmt: skip


def cuped(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float]:
    """Y - theta (X - mean X) with theta = cov(X, Y) / var(X), fitted on both arms together."""
    theta = np.cov(x, y)[0, 1] / x.var(ddof=1)
    return y - theta * (x - x.mean()), float(theta)


def ab_test(world: World, control: np.ndarray, treatment: np.ndarray, sessions: int = 4, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    users = np.arange(world.n_users)
    pre = simulate_clicks(world, users, control, sessions, rng)  # the week before: everyone on control
    arm = rng.permutation(len(users)) % 2 == 1
    slates = np.where(arm[:, None], treatment, control)
    y = simulate_clicks(world, users, slates, sessions, rng)
    plain = compare(y[~arm], y[arm])
    adj, theta = cuped(y, pre)
    # Power for both analyses at the same effect size, so the user counts are comparable.
    with_cuped = compare(adj[~arm], adj[arm], effect=plain.treatment_mean - plain.control_mean)
    var_cut = 1 - adj.var() / y.var()
    return {
        "users_per_arm": int((~arm).sum()),
        "sessions": sessions,
        "plain": plain.as_dict(),
        "cuped": with_cuped.as_dict(),
        "cuped_theta": round(theta, 4),
        "cuped_variance_reduction": round(float(var_cut), 4),
        "pre_post_correlation": round(float(np.corrcoef(pre, y)[0, 1]), 4),
    }


def aa_false_positive_rate(
    world: World, control: np.ndarray, splits: int = 400, sessions: int = 4, seed: int = 1
) -> dict:
    rng = np.random.default_rng(seed)
    users = np.arange(world.n_users)
    pre = simulate_clicks(world, users, control, sessions, rng)
    y = simulate_clicks(world, users, control, sessions, rng)
    adj, _ = cuped(y, pre)
    hits_plain = hits_cuped = 0
    for _ in range(splits):
        arm = rng.permutation(len(users)) % 2 == 1
        hits_plain += compare(y[~arm], y[arm]).p_value < 0.05
        hits_cuped += compare(adj[~arm], adj[arm]).p_value < 0.05
    return {"splits": splits, "plain": hits_plain / splits, "cuped": hits_cuped / splits}
