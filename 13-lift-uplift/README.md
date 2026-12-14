# Lift: send the coupon only to the customers it changes

Most marketing models answer the wrong question. A "response model" predicts who is likely to
buy, and the campaign goes to them. But many of those customers would have bought anyway, so the
discount just gives margin away, and some customers buy *less* when you message them. The
question that pays is causal: **how much does the coupon change this customer's chance of
buying?** That is uplift modeling, the same idea behind targeting at Uber, Booking.com and most
large e-commerce teams.

Lift trains five models on a randomised coupon pilot, picks a targeting rule by its estimated
profit, proves that estimate is trustworthy before launch, and serves coupon decisions over an
API. Because the data is simulated, every customer's true effect is known, so every claim below
is checked against the truth.

Rolled out to 200,000 new customers (true expected values):

| Policy | Coupons sent | Profit per customer | Extra profit per 1,000 customers | Coupons that lose money |
|---|---|---|---|---|
| **Lift: coupon where it pays for itself** | 34.0% | **$7.62** | **$941** | 5.7% |
| Response model, same number of coupons | 34.0% | $6.55 | -$131 | 61.0% |
| Coupon for everyone | 100.0% | $6.67 | -$12 | 60.5% |
| No coupons | 0% | $6.68 | $0 | 0% |
| Oracle (knows every true effect) | 39.5% | $7.68 | $996 | 0% |

Lift keeps 95% of the oracle's extra profit. The response model, given the same budget, loses
money: it spends most coupons on people who would buy anyway and sends 740 to customers the
coupon pushes away (Lift sends 138).

All numbers come from [`artifacts/report.md`](artifacts/report.md). `lift experiment --write`
rebuilds it in about 11 seconds, and CI reruns it and fails if any of 9 gates is missed.

## What else the benchmark shows

On 30,000 held-out pilot customers:

| Model | Qini | Buy-rate lift in top 10% | Rank correlation with the true effect |
|---|---|---|---|
| Response model | 0.0063 | +2.5 pts | 0.33 |
| S-learner (chosen) | 0.0155 | +33.9 pts | 0.91 |
| T-learner | 0.0145 | +32.7 pts | 0.85 |
| X-learner | 0.0154 | +34.4 pts | 0.91 |
| DR-learner | 0.0146 | +35.1 pts | 0.87 |

- **You can value a policy before running it.** The off-policy (inverse propensity) estimate of
  the chosen rule on the pilot's test half was $7.62 ± $0.12 per customer; the true value on the
  same customers was $7.69.
- **Old campaign logs lie.** In last year's log marketing chose who got coupons (mostly engaged,
  frequent buyers). The naive "coupon vs no coupon" difference says +14.8 points; the truth is
  +8.3. Propensity weighting gives +9.1 and the cross-fitted doubly robust estimate +8.6, both
  within their error bars.

## Sample output

```text
$ lift train && lift serve &
$ curl -s -X POST localhost:8000/v1/decide -H 'content-type: application/json' -d '{"tenure_months": 30,
    "orders_12m": 1, "days_since_last": 75, "avg_basket": 70, "email_open_rate": 0.5, "discount_share": 0.7,
    "app_user": 0, "support_contacts_90d": 0, "region": 1}'
{"uplift":0.5243,"p_buy_without":0.1692,"p_buy_with":0.6935,"expected_extra_profit":9.777,
 "send_coupon":true,"segment":"persuadable: the coupon pays for itself"}

$ curl -s -X POST localhost:8000/v1/decide -H 'content-type: application/json' -d '{"tenure_months": 30,
    "orders_12m": 4, "days_since_last": 20, "avg_basket": 70, "email_open_rate": 0.05, "discount_share": 0.1,
    "app_user": 1, "support_contacts_90d": 4, "region": 1}'
{"uplift":-0.1437,"p_buy_without":0.2311,"p_buy_with":0.0874,"expected_extra_profit":-4.685,
 "send_coupon":false,"segment":"sleeping dog: the coupon makes them less likely to buy"}
```

A frequent buyer who ordered six days ago comes back as `"sure thing: likely to buy anyway"`
(p_buy_without 0.72, no coupon), and a customer gone for 600 days as a lost cause.

## Architecture

```text
 randomised pilot (90k)  ──► 40k train ──► response, S-, T-, X-, DR-learner (gradient boosting)
                         ──► 20k validate: pick the rule with the best off-policy profit
                         ──► 30k test: Qini, top-k lift, decile calibration, error vs truth,
                                       off-policy value vs true value
 rollout (200k new)      ──► Lift vs response targeting vs coupon-for-all vs none vs oracle
 biased campaign log     ──► naive vs IPW vs doubly robust average effect
 FastAPI                 ──► /v1/decide, /v1/decide/batch, /v1/policy, /metrics
```

- **Simulator** (`simulate.py`): nine customer features and four hidden kinds of customer.
  Persuadables are lapsing bargain hunters, sure things are frequent recent buyers, lost causes
  are long gone, and sleeping dogs are unhappy customers who rarely open email and buy less when
  messaged. Margin 40%, a 10% discount paid only on a purchase, 5 cents to send.
- **Learners** (`learners.py`): the response model as the baseline; the S-learner (treatment as
  a feature), T-learner (one model per arm), X-learner (imputed effects blended by propensity)
  and DR-learner (doubly robust pseudo-outcomes with cross-fitting), all on the same
  gradient-boosted trees so the comparison is about the method.
- **Decision rule**: send when `p_with * basket * (margin - discount) - send_cost > p_without *
  basket * margin`, so the coupon has to pay for the discount it gives to people who would have
  bought anyway.
- **Evaluation** (`evaluate.py`): Qini curves and area, observed lift in the top k, predicted vs
  observed lift by decile, and inverse-propensity policy value with its standard error.

## Quickstart

```bash
cd 13-lift-uplift
pip install -e ".[dev]"
pytest                         # 15 tests
lift experiment --write        # the benchmark and report, about 11 s
lift train                     # trains the chosen learner, saves artifacts/model.pkl
lift decide '{"tenure_months": 30, "orders_12m": 1, "days_since_last": 75, "avg_basket": 70,
  "email_open_rate": 0.5, "discount_share": 0.7, "app_user": 0, "support_contacts_90d": 0, "region": 1}'
lift serve                     # POST /v1/decide, /v1/decide/batch; GET /v1/policy, /metrics
```

Everything runs offline; no services or keys.

## Stack

Python 3.11+, NumPy, scikit-learn (HistGradientBoosting), causal inference (randomised
experiments, propensity scores, doubly robust estimation, cross-fitting), FastAPI, pytest, Ruff,
GitHub Actions (tests on 3.11 and 3.13, the profit benchmark as a gate, and a smoke test of the
running service).

## Limits

- The data is simulated, so the effect sizes and the share of each kind of customer come from
  the simulator, not from a real shop. The point is that the methods are checked against a
  known truth; real data would only allow the experiment-based checks (Qini, off-policy value).
- One treatment and one outcome (bought in the campaign window). Real campaigns also care about
  basket size, long-term value and how often a customer can be contacted.
- The model is trained once on a pilot. In production the rule would be refreshed from a small
  always-on random holdout, which is also what keeps the off-policy estimates honest.
- The service decides per request and does not enforce a budget; to spend a fixed budget, sort
  by `expected_extra_profit` and cut at the budget.
