"""The Lift benchmark: a randomised coupon pilot, five ways to pick who gets the coupon, and a rollout.

1. Pilot: 90,000 customers, half randomly sent a 10%-off coupon. Split 40k train / 20k validate / 30k test.
2. Fit five learners on train. Pick the targeting rule on validation, by off-policy profit.
3. Judge every learner on test: Qini, uplift in the top 10% and 30%, decile calibration, and (because this is a
   simulation) error against each customer's true effect.
4. Value the chosen rule on test two ways, off-policy from the experiment and with the true probabilities, to
   show the off-policy estimate can be trusted before launch.
5. Roll out to 200,000 new customers: uplift targeting vs. coupon for all, the classic response model at the same
   volume, no coupons, and the oracle that knows every true effect.
6. Last year's campaign log, where marketing chose who got coupons: the naive difference is biased;
   propensity weighting and doubly robust estimates recover the true average effect.
"""

from __future__ import annotations

import time

import numpy as np

from lift import evaluate as ev
from lift.learners import LEARNERS, ate_estimates, estimate_propensity, fit
from lift.simulate import DISCOUNT, FEATURES, MARGIN, SEND_COST, Customers, customers, experiment, observational

SEED = 13
N_PILOT = 90_000
N_ROLLOUT = 200_000
N_OBS = 60_000


def _slice(d: dict, idx: np.ndarray) -> dict:
    c = d["c"]
    return {"c": Customers(c.x[idx], c.p0[idx], c.p1[idx]), "t": d["t"][idx], "y": d["y"][idx], "e": d["e"][idx]}


def decide(model, x: np.ndarray, basket: np.ndarray, volume: int | None = None) -> np.ndarray:
    """Send a coupon where it is expected to pay for itself; the response model takes the top `volume` buyers."""
    tau, p0, p1 = model.predict(x)
    if model.name == "response":
        treat = np.zeros(len(x), bool)
        treat[np.argsort(-tau, kind="stable")[:volume]] = True
        return treat
    return ev.profit_if_treated(p0, p1, basket) > 0


def _true_summary(c: Customers, treat: np.ndarray) -> dict:
    u = c.uplift
    gain = c.incremental_profit()
    return {
        "sent_share": float(treat.mean()),
        "profit_per_customer": float(c.profit(treat).mean()),
        "extra_profit_vs_no_coupon_per_1k": float(1000 * gain[treat].sum() / len(u)),
        "extra_buyers_per_1k": float(1000 * u[treat].sum() / len(u)),
        "coupons_to_sure_things_share": float(((u < 0.02) & (c.p0 > 0.5))[treat].mean()) if treat.any() else 0.0,
        "coupons_to_sleeping_dogs": int(((u < 0) & treat).sum()),
        "coupons_wasted_share": float((gain[treat] <= 0).mean()) if treat.any() else 0.0,
    }


def run(seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    pilot = experiment(N_PILOT, rng)
    idx = rng.permutation(N_PILOT)
    tr, va, te = (_slice(pilot, idx[a:b]) for a, b in ((0, 40_000), (40_000, 60_000), (60_000, N_PILOT)))

    models, timings = {}, {}
    for name in LEARNERS:
        s = time.perf_counter()
        models[name] = fit(name, tr["c"].x, tr["t"], tr["y"], tr["e"], seed=seed)
        timings[name] = round(time.perf_counter() - s, 2)

    # Choose the learner on validation by the off-policy value of its targeting rule.
    val_value = {}
    for name in LEARNERS[1:]:
        treat = decide(models[name], va["c"].x, va["c"].basket)
        val_value[name] = ev.realised_profit(treat, va["t"], va["y"], va["c"].basket, va["e"])
    chosen = max(val_value, key=val_value.get)

    # Judge every learner on test.
    tc, tt, ty, te_e = te["c"], te["t"], te["y"], te["e"]
    learners = {}
    for name in LEARNERS:
        tau, _, _ = models[name].predict(tc.x)
        q = ev.qini(tau, tt, ty)
        cal = ev.decile_calibration(tau, tt, ty)
        learners[name] = {
            "qini": q["qini"],
            "qini_curve": {"fraction": q["fraction"], "incremental": q["incremental"]},
            "uplift_top10": ev.uplift_at(tau, tt, ty, 0.10),
            "uplift_top30": ev.uplift_at(tau, tt, ty, 0.30),
            "spearman_deciles": cal["spearman"],
            "deciles": cal,
            "rank_corr_with_true_uplift": float(
                np.corrcoef(np.argsort(np.argsort(tau)), np.argsort(np.argsort(tc.uplift)))[0, 1]
            ),
            "rmse_vs_true_uplift": float(np.sqrt(np.mean((tau - tc.uplift) ** 2))) if name != "response" else None,
            "fit_seconds": timings[name],
            "validation_profit_per_customer": val_value.get(name),
        }

    # Off-policy value on test vs the truth on the same customers.
    chosen_treat = decide(models[chosen], tc.x, tc.basket)
    n = len(tt)
    w = np.where(tt == 1, 1 / te_e, 1 / (1 - te_e))
    match = chosen_treat.astype(int) == tt
    val = np.where(tt == 1, ty * tc.basket * (MARGIN - DISCOUNT) - SEND_COST, ty * tc.basket * MARGIN)
    contrib = match * w * val
    ope = {
        "estimated_profit_per_customer": float(contrib.mean()),
        "se": float(contrib.std(ddof=1) / np.sqrt(n)),
        "true_profit_per_customer": float(tc.profit(chosen_treat).mean()),
    }

    # Profit by targeting depth for the chosen learner (off-policy, on test).
    _, p0_te, p1_te = models[chosen].predict(tc.x)
    gain_te = ev.profit_if_treated(p0_te, p1_te, tc.basket)
    order = np.argsort(-gain_te, kind="stable")
    depth = []
    for frac in (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        treat = np.zeros(n, bool)
        treat[order[: int(frac * n)]] = True
        depth.append(
            {
                "fraction": frac,
                "estimated": ev.realised_profit(treat, tt, ty, tc.basket, te_e),
                "true": float(tc.profit(treat).mean()),
            }
        )

    # Rollout to new customers.
    roll = customers(N_ROLLOUT, rng)
    uplift_treat = decide(models[chosen], roll.x, roll.basket)
    volume = int(uplift_treat.sum())
    policies = {
        "uplift": uplift_treat,
        "response_same_volume": decide(models["response"], roll.x, roll.basket, volume),
        "coupon_for_all": np.ones(N_ROLLOUT, bool),
        "no_coupon": np.zeros(N_ROLLOUT, bool),
        "oracle": roll.incremental_profit() > 0,
    }
    rollout = {k: _true_summary(roll, v) for k, v in policies.items()}

    # Observational log with biased targeting.
    obs = observational(N_OBS, rng)
    e_hat = estimate_propensity(obs["c"].x, obs["t"], seed=seed)
    est = ate_estimates(obs["c"].x, obs["t"], obs["y"], e_hat, seed=seed)
    true_ate = float(obs["c"].uplift.mean())
    for v in est.values():
        v["error_in_se"] = float((v["ate"] - true_ate) / v["se"])
    rct = ate_estimates(tc.x, tt, ty, te_e, seed=seed)

    return {
        "seed": seed,
        "features": FEATURES,
        "pilot": {
            "customers": N_PILOT,
            "train": 40_000,
            "validate": 20_000,
            "test": 30_000,
            "buy_rate_no_coupon": float(pilot["y"][pilot["t"] == 0].mean()),
            "buy_rate_coupon": float(pilot["y"][pilot["t"] == 1].mean()),
            "true_ate": float(pilot["c"].uplift.mean()),
            "share_hurt_by_coupon": float((pilot["c"].uplift < 0).mean()),
            "share_worth_a_coupon": float((pilot["c"].incremental_profit() > 0).mean()),
        },
        "chosen": chosen,
        "learners": learners,
        "off_policy": ope,
        "depth_curve": depth,
        "rollout": {"customers": N_ROLLOUT, "policies": rollout},
        "observational": {
            "customers": N_OBS,
            "treated_share": float(obs["t"].mean()),
            "true_ate": true_ate,
            "estimates": est,
            "propensity_range": [float(e_hat.min()), float(e_hat.max())],
        },
        "rct_test_ate": rct,
        "seconds": round(time.perf_counter() - t0, 1),
    }
