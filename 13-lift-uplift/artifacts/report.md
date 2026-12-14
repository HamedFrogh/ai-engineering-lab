# Lift benchmark

A simulated online shop and a 10%-off coupon. Pilot: 90,000 customers, half sent the coupon at random. Buy rate 24.7% without the coupon, 32.4% with it. Because it is a simulation, every customer's true effect is known: 10.4% buy less when sent a coupon, and the coupon only pays for itself for 39.4%.

Learners trained on 40,000 customers, the targeting rule chosen on 20,000, everything below scored on 30,000 held-out customers. Chosen: **S-learner**.

## Who does the coupon change? (held-out test)

| Model | Qini | Buy-rate lift in top 10% | Buy-rate lift in top 30% | Decile calibration (Spearman) | Rank corr. with true effect | Fit |
|---|---|---|---|---|---|---|
| response model (who is likely to buy) | 0.0063 | +2.5 pts | +10.2 pts | 0.68 | 0.33 | 0.3 s |
| S-learner | 0.0155 | +33.9 pts | +22.1 pts | 1.00 | 0.91 | 0.4 s |
| T-learner | 0.0145 | +32.7 pts | +21.2 pts | 1.00 | 0.85 | 0.4 s |
| X-learner | 0.0154 | +34.4 pts | +21.8 pts | 0.96 | 0.91 | 0.8 s |
| DR-learner | 0.0146 | +35.1 pts | +21.5 pts | 0.96 | 0.87 | 2.1 s |

## Rollout to 200,000 new customers (true expected values)

| Policy | Coupons sent | Profit per customer | Extra profit per 1,000 customers | Extra buyers per 1,000 | Coupons that lose money | Coupons to customers it pushes away |
|---|---|---|---|---|---|---|
| Lift: coupon where it pays for itself | 34.0% | $7.62 | $941 | 71.3 | 5.7% | 138 |
| Response model, same number of coupons | 34.0% | $6.55 | -$131 | 42.1 | 61.0% | 740 |
| Coupon for everyone | 100.0% | $6.67 | -$12 | 83.8 | 60.5% | 20,666 |
| No coupons | 0.0% | $6.68 | $0 | 0.0 | 0.0% | 0 |
| Oracle (knows every true effect) | 39.5% | $7.68 | $996 | 77.4 | 0.0% | 0 |

## Can you trust the estimate before launch?

Off-policy (inverse propensity) value of the chosen rule on the test half of the pilot: $7.62 ± 0.12 per customer. True value on the same customers: $7.69.

| Share targeted (best first) | Estimated profit per customer | True |
|---|---|---|
| 0% | $6.83 | $6.73 |
| 5% | $7.15 | $7.14 |
| 10% | $7.31 | $7.34 |
| 20% | $7.50 | $7.58 |
| 30% | $7.61 | $7.67 |
| 40% | $7.63 | $7.69 |
| 50% | $7.60 | $7.67 |
| 60% | $7.55 | $7.64 |
| 80% | $7.30 | $7.46 |
| 100% | $6.58 | $6.73 |

## Last year's campaign log (60,000 customers, marketing picked who got coupons)

Marketing sent coupons to 59%, mostly engaged, frequent buyers. True average effect: +8.34%.

| Estimate | Average effect | Standard error | Off by |
|---|---|---|---|
| naive (coupon vs no coupon) | +14.76% | 0.36% | +17.6 SE |
| inverse propensity weighting | +9.05% | 0.48% | +1.5 SE |
| doubly robust (cross-fitted) | +8.64% | 0.37% | +0.8 SE |

## Gates

- PASS: chosen uplift model's Qini >= 2x the response model's
- PASS: every uplift learner ranks true effects better than the response model
- PASS: Lift policy beats coupon-for-all, response targeting and no coupons
- PASS: Lift policy keeps >= 85% of the oracle's extra profit
- PASS: Lift sends fewer coupons to sleeping dogs than the response model
- PASS: off-policy estimate within 3 SE of the true policy value
- PASS: chosen model's decile calibration Spearman >= 0.8
- PASS: biased campaign log: naive estimate off by > 5 SE
- PASS: biased campaign log: IPW and DR within 3 SE of the truth

Whole benchmark: 10.9 s on one CPU core.
