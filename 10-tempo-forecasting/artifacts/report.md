# Tempo backtest report

300 store-product series, 910 days (19% of days with zero sales, 81 series with a level shift in the last year). The model trained on 604,800 rows from 72 weekly origins, was calibrated on 8 later origins, and was tested on the last 23 weekly origins, each forecasting 28 days ahead (193,200 forecasts). Training took 65 s on a CPU.

## Point accuracy (MASE, lower is better; 1.0 = as good as last week's same-weekday on history)

| Forecaster | MASE | Week 1 | Week 4 |
|---|---|---|---|
| Seasonal naive (same weekday last week) | 0.924 | 0.912 | 0.940 |
| Mean of the same weekday, last 4 weeks | 0.769 | | |
| **Global gradient-boosted model (median)** | **0.646** | 0.634 | 0.660 |

Weighted quantile loss over 7 quantiles: **0.926** for the model against 2.314 for the naive forecast used as every quantile.

## Are the ranges honest? (coverage of the true sales, width in units of the series' level)

| Interval | Target | Coverage | Width | Coverage after a level shift |
|---|---|---|---|---|
| Naive, from its own past errors | 80% | 77.3% | 2.43 | |
| Model quantiles, raw | 80% | 79.5% | 2.12 | 79.3% |
| **Model + conformal calibration** | 80% | **80.5%** | 2.14 | 80.4% |
| Naive, from its own past errors | 95% | 92.1% | 3.59 | |
| Model quantiles, raw | 95% | 89.7% | 2.72 | 89.7% |
| **Model + conformal calibration** | 95% | **95.0%** | 3.20 | 95.0% |

Next-week 80% intervals walked forward one week at a time: a fixed conformal margin covers 80.5% overall and 80.5% on level-shifted series; adaptive conformal (each series widens after a miss, narrows after a hit) covers **80.2%** and **80.1%**.

## Does it make better orders? (share of the profit perfect knowledge of demand would earn)

| Daily order rule | Profit kept |
|---|---|
| Order what sold on the same weekday last week | 34.3% |
| Order the median forecast | 55.0% |
| **Order the critical-ratio quantile (price - cost) / price** | **59.1%** |

## Gates

- PASS: point accuracy: global model MASE / seasonal naive MASE <= 0.80
- PASS: distribution: global model WQL / seasonal naive WQL <= 0.60
- PASS: calibration: conformal 95% interval covers 93-97% of test days
- PASS: calibration: conformal 80% interval covers 77-83% of test days
- PASS: drift: adaptive 80% interval covers 77-83% on series with a level shift
- PASS: decision: ordering the critical-ratio quantile beats ordering the median
- PASS: decision: forecast-driven orders keep >= 0.15 more of the perfect-knowledge profit than naive orders
