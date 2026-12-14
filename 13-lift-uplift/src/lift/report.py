"""Gates and the Markdown report."""

from __future__ import annotations

import json
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
NAMES = {
    "response": "response model (who is likely to buy)",
    "s_learner": "S-learner",
    "t_learner": "T-learner",
    "x_learner": "X-learner",
    "dr_learner": "DR-learner",
}
POLICIES = {
    "uplift": "Lift: coupon where it pays for itself",
    "response_same_volume": "Response model, same number of coupons",
    "coupon_for_all": "Coupon for everyone",
    "no_coupon": "No coupons",
    "oracle": "Oracle (knows every true effect)",
}


def _money(v: float) -> str:
    return f"-${-v:,.0f}" if v < 0 else f"${v:,.0f}"


def gates(r: dict) -> dict[str, bool]:
    lr = r["learners"]
    best = lr[r["chosen"]]
    pol = r["rollout"]["policies"]
    up, resp = pol["uplift"], pol["response_same_volume"]
    ope = r["off_policy"]
    est = r["observational"]["estimates"]
    return {
        "chosen uplift model's Qini >= 2x the response model's": best["qini"] >= 2 * lr["response"]["qini"],
        "every uplift learner ranks true effects better than the response model": all(
            lr[k]["rank_corr_with_true_uplift"] > lr["response"]["rank_corr_with_true_uplift"] + 0.2
            for k in lr
            if k != "response"
        ),
        "Lift policy beats coupon-for-all, response targeting and no coupons": up["profit_per_customer"]
        > max(pol[k]["profit_per_customer"] for k in ("coupon_for_all", "response_same_volume", "no_coupon")),
        "Lift policy keeps >= 85% of the oracle's extra profit": up["extra_profit_vs_no_coupon_per_1k"]
        >= 0.85 * pol["oracle"]["extra_profit_vs_no_coupon_per_1k"],
        "Lift sends fewer coupons to sleeping dogs than the response model": up["coupons_to_sleeping_dogs"]
        < resp["coupons_to_sleeping_dogs"],
        "off-policy estimate within 3 SE of the true policy value": abs(
            ope["estimated_profit_per_customer"] - ope["true_profit_per_customer"]
        )
        <= 3 * ope["se"],
        "chosen model's decile calibration Spearman >= 0.8": best["spearman_deciles"] >= 0.8,
        "biased campaign log: naive estimate off by > 5 SE": abs(est["naive"]["error_in_se"]) > 5,
        "biased campaign log: IPW and DR within 3 SE of the truth": abs(est["ipw"]["error_in_se"]) <= 3
        and abs(est["dr"]["error_in_se"]) <= 3,
    }


def markdown(r: dict) -> str:
    g = gates(r)
    p = r["pilot"]
    lines = [
        "# Lift benchmark",
        "",
        f"A simulated online shop and a 10%-off coupon. Pilot: {p['customers']:,} customers, half sent the "
        f"coupon at random. Buy rate {p['buy_rate_no_coupon']:.1%} without the coupon, {p['buy_rate_coupon']:.1%} "
        f"with it. Because it is a simulation, every customer's true effect is known: "
        f"{p['share_hurt_by_coupon']:.1%} buy less when sent a coupon, and the coupon only pays for itself for "
        f"{p['share_worth_a_coupon']:.1%}.",
        "",
        f"Learners trained on {p['train']:,} customers, the targeting rule chosen on {p['validate']:,}, everything "
        f"below scored on {p['test']:,} held-out customers. Chosen: **{NAMES[r['chosen']]}**.",
        "",
        "## Who does the coupon change? (held-out test)",
        "",
        "| Model | Qini | Buy-rate lift in top 10% | Buy-rate lift in top 30% | Decile calibration (Spearman) "
        "| Rank corr. with true effect | Fit |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, m in r["learners"].items():
        lines.append(
            f"| {NAMES[k]} | {m['qini']:.4f} | {100 * m['uplift_top10']:+.1f} pts | "
            f"{100 * m['uplift_top30']:+.1f} pts | "
            f"{m['spearman_deciles']:.2f} | {m['rank_corr_with_true_uplift']:.2f} | {m['fit_seconds']:.1f} s |"
        )
    pol = r["rollout"]["policies"]
    lines += [
        "",
        f"## Rollout to {r['rollout']['customers']:,} new customers (true expected values)",
        "",
        "| Policy | Coupons sent | Profit per customer | Extra profit per 1,000 customers | Extra buyers per 1,000 "
        "| Coupons that lose money | Coupons to customers it pushes away |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, m in pol.items():
        lines.append(
            f"| {POLICIES[k]} | {m['sent_share']:.1%} | ${m['profit_per_customer']:.2f} | "
            f"{_money(m['extra_profit_vs_no_coupon_per_1k'])} | {m['extra_buyers_per_1k']:.1f} | "
            f"{m['coupons_wasted_share']:.1%} | {m['coupons_to_sleeping_dogs']:,} |"
        )
    ope = r["off_policy"]
    lines += [
        "",
        "## Can you trust the estimate before launch?",
        "",
        f"Off-policy (inverse propensity) value of the chosen rule on the test half of the pilot: "
        f"${ope['estimated_profit_per_customer']:.2f} ± {ope['se']:.2f} per customer. True value on the same "
        f"customers: ${ope['true_profit_per_customer']:.2f}.",
        "",
        "| Share targeted (best first) | Estimated profit per customer | True |",
        "|---|---|---|",
    ]
    for d in r["depth_curve"]:
        lines.append(f"| {d['fraction']:.0%} | ${d['estimated']:.2f} | ${d['true']:.2f} |")
    o = r["observational"]
    lines += [
        "",
        f"## Last year's campaign log ({o['customers']:,} customers, marketing picked who got coupons)",
        "",
        f"Marketing sent coupons to {o['treated_share']:.0%}, mostly engaged, frequent buyers. "
        f"True average effect: {o['true_ate']:+.2%}.",
        "",
        "| Estimate | Average effect | Standard error | Off by |",
        "|---|---|---|---|",
    ]
    names = {
        "naive": "naive (coupon vs no coupon)",
        "ipw": "inverse propensity weighting",
        "dr": "doubly robust (cross-fitted)",
    }
    for k, v in o["estimates"].items():
        lines.append(f"| {names[k]} | {v['ate']:+.2%} | {v['se']:.2%} | {v['error_in_se']:+.1f} SE |")
    lines += ["", "## Gates", ""]
    lines += [f"- {'PASS' if ok else 'FAIL'}: {name}" for name, ok in g.items()]
    lines += ["", f"Whole benchmark: {r['seconds']} s on one CPU core."]
    return "\n".join(lines) + "\n"


def write(r: dict) -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "report.json").write_text(json.dumps(r, indent=2) + "\n")
    (ARTIFACTS / "report.md").write_text(markdown(r))


def load() -> dict:
    return json.loads((ARTIFACTS / "report.json").read_text())
