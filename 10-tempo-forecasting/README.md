# Tempo: demand forecasts with honest ranges, turned into order quantities

Retailers, delivery apps and supply-chain teams don't need one number for next week's sales; they
need a range they can trust and a decision: how many to order. Tempo trains one global
gradient-boosted model across 300 store-product series to forecast 28 days of daily sales at 7
quantiles, calibrates its ranges with conformal prediction so an "80% range" really holds the
truth 80% of the time, and turns the forecast into an order quantity with the newsvendor rule.
A rolling-origin backtest over the last six months checks every claim, and CI reruns it.

| What | Result (23 weekly forecast origins, 193,200 daily forecasts) |
|---|---|
| Point accuracy (MASE) vs "same weekday last week" | **0.646 vs 0.924** (30% lower error); 0.769 for the mean of the last 4 same weekdays |
| Whole distribution (weighted quantile loss) | **0.93 vs 2.31** for the naive forecast |
| 95% range: raw model quantiles → after conformal calibration | covers **89.7% → 95.0%** of real sales, and is still narrower than the naive range (3.20 vs 3.59 times the series' daily level) |
| 80% range after calibration | covers **80.5%** (raw 79.5%; naive 77.3% and wider) |
| Profit kept vs perfect knowledge of demand | **59.1%** ordering the critical-ratio quantile, 55.0% ordering the median forecast, 34.3% ordering last week's sales |

All numbers come from [`artifacts/report.md`](artifacts/report.md). `tempo backtest --write`
rebuilds it in about 2 minutes on one CPU core, and CI reruns it and fails if any of 7 gates is
missed.

```text
$ tempo forecast 2 9 --days 7          # store 2, product 9
day  median   80% range
  1       9       4 to    16
  2       5       2 to    10
  3       9       4 to    16
  4      10       4 to    17
  5      10       5 to    17
  6      11       5 to    19
  7      19      10 to    30           # Sunday, this product's busiest day
$ tempo order 2 9 --days 7 --on-hand 20
{ "critical_ratio": 0.622, "expected_demand": 75.98, "stock_target": 79.46, "order": 60.0, ... }
```

## The data

Real retail panels like M5 need an account and a large download, so Tempo simulates one
(`simulate.py`) with what makes them hard: 10 stores × 30 products × 910 days of negative-binomial
counts, weekly and yearly seasonality per category, holidays, promotions with a dip after, slow
sellers (19% of days have zero sales), stock-outs that censor sales to zero, and sudden level
shifts in a quarter of the series in the final year. Each product has its own price and unit
cost, so margins run from thin to fat.

## How it works

```
history up to day d ──► features per (series, d, h):  recent levels, same-weekday means, trend,
                        zero share, promotions and holidays known ahead, weekday, season, horizon
                        (sales divided by the series' recent level, so one model fits all 300)
        │
        ▼
 one HistGradientBoosting quantile model per q ∈ {5, 10, 25, 50, 75, 90, 95%}, on jittered sales
        │
        ├─► point forecast: the median
        ├─► ranges: conformalized quantile regression, each side calibrated on the 8 most recent
        │           weeks whose outcomes are known, separately per forecast week
        │           (+ adaptive conformal: each series widens its range after a miss)
        └─► orders: stock the (price − cost) / price quantile of next week's demand, minus stock on hand
```

- **One global model** (`models.py`) instead of 300 small ones: series share what they have in
  common (weekly shape, promotions, holidays) and the model can forecast a series that has little
  history. This is the approach behind the top entries in the M5 retail forecasting competition.
- **Counts need care.** A fifth of the targets are exactly zero, and the low-quantile models simply
  stopped at zero. Tempo learns quantiles of jittered sales, y + U(0, 1), and maps them back with
  ⌈Q − 1⌉ (Machado and Santos Silva, 2005); ranges are judged on jittered sales too, the standard
  way to measure coverage for whole numbers.
- **Conformal calibration** (`conformal.py`): the lower and upper bounds are each corrected by how
  far the truth fell outside them on recent weeks, which guarantees the target coverage as long as
  the near future behaves like the recent past. Adaptive conformal inference (ACI) handles the
  case where it doesn't, series by series.
- **Newsvendor** (`forecaster.order`): if a unit sells for p and costs c, running out costs p − c and
  a leftover costs c, so the best stock is the (p − c) / p quantile of demand. Fat margins order
  more, thin margins order less.

## What the numbers say, honestly

- **Calibration is where the work pays off.** The raw 95% range covered only 89.7%; conformal
  fixed that with a range that is still narrower than the naive one.
- **The quantiles matter less than you'd hope for ordering here.** Ordering the critical-ratio
  quantile beats ordering the median by 4 points of profit; most of the gain over the naive rule
  comes from a better forecast, not from the newsvendor step.
- **The level shifts didn't break the static calibration** in this backtest (80.5% coverage on
  shifted series), because the features already track each series' recent level. ACI matched it
  (80.1%) rather than rescuing it, so the drift gate here checks that ACI does no harm, not that it
  was needed.
- **Accuracy fades slowly with the horizon:** MASE 0.634 in week 1, 0.660 in week 4.

## Run it

```bash
pip install -e ".[dev]"
tempo backtest --write             # every forecaster, the ranges and the order rules (~2 min)
tempo check                        # gates on the committed report
tempo train                        # train on all history, save artifacts/forecaster.pkl (~80 s)
tempo forecast 2 9 --days 14
tempo order 2 9 --days 7 --on-hand 20
tempo serve --port 8000            # then:
curl -s 'localhost:8000/v1/forecast/2/9?horizon=14&level=95'
curl -s -X POST localhost:8000/v1/order -H 'content-type: application/json' \
  -d '{"store": 2, "product": 9, "days": 7, "on_hand": 20, "price": 35, "unit_cost": 13}'
```

`/metrics` counts forecasts and orders in Prometheus format. Everything runs offline; there are no
API keys. The saved model is a pickle written by `tempo train` and is not committed.

## Limits

- The data is simulated. It is built to be hard in the ways real retail data is, but the absolute
  numbers will not carry over to a real chain.
- Stock-outs are left in the history as zeros, as they usually are in raw sales data. A production
  system would mark them and treat them as censored demand.
- The order rule treats the days of the week as independent when it adds up demand, which
  understates the range when a whole week runs hot or cold; it also ignores lead times, pack sizes
  and shelf life.
- One backtest window and one simulated world: no confidence intervals on the metrics.

## Stack

Python 3.11+, scikit-learn (HistGradientBoosting quantile regression), NumPy, conformal prediction
(CQR, ACI), FastAPI and Uvicorn, pytest, Ruff, GitHub Actions.
