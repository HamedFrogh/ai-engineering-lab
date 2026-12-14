# Apprentice distillation report

Teacher: `simulated-llm`. Student trained on 2000 teacher labels (about $0.4893 of LLM calls).

Evaluated on 2,880 human-labelled Banking77 test messages (72 intents).

| | Accuracy | LLM calls | Cost per 1M messages |
|---|---|---|---|
| LLM only | 93.96% | 100% | $243.98 |
| Student only | 83.37% | 0% | $0 |
| Cascade (threshold 0.7552) | 93.82% | 26.2% | $63.88 |

Student: 1903.5 KB on disk, 0.074 ms per message on CPU. Calibration error (ECE) 0.794 before temperature scaling, 0.033 after (T = 0.109).

## Accuracy vs coverage

| Threshold | Handled by student | Accuracy |
|---|---|---|
| 0.0 | 100.0% | 83.37% |
| 0.3 | 95.6% | 86.25% |
| 0.5 | 87.3% | 89.86% |
| 0.7 | 77.0% | 93.06% |
| 0.8 | 70.9% | 94.34% |
| 0.9 | 61.9% | 95.14% |
| 0.95 | 53.2% | 95.49% |
| 1.01 | 0.0% | 93.96% |

## Learning curve (student accuracy by labels bought)

| Labels | Uncertainty sampling | Random |
|---|---|---|
| 250 | 45.52% | 45.52% |
| 500 | 60.97% | 58.02% |
| 750 | 68.44% | 65.10% |
| 1000 | 72.50% | 70.03% |
| 1250 | 76.63% | 74.41% |
| 1500 | 79.58% | 77.19% |
| 1750 | 81.46% | 79.37% |
| 2000 | 83.37% | 80.76% |

## A week with a product launch on day 3 (virtual cards, Apple Pay and Google Pay)

| Day | Escalated | New intents seen | Student accuracy | Cascade accuracy | Alert | Retrained | Cascade accuracy without retraining |
|---|---|---|---|---|---|---|---|
| 0 | 27.8% | 0.0% | 84.00% | 94.80% |  |  | 94.80% |
| 1 | 21.6% | 0.0% | 86.80% | 94.00% |  |  | 94.00% |
| 2 | 27.2% | 0.0% | 79.80% | 93.20% |  |  | 93.20% |
| 3 (launch) | 33.6% | 6.6% | 70.00% | 87.80% | yes | yes | 87.80% |
| 4 | 23.6% | 0.0% | 79.60% | 90.00% |  |  | 87.40% |
| 5 | 24.2% | 0.0% | 79.20% | 91.80% |  |  | 90.20% |
| 6 | 23.2% | 0.0% | 82.80% | 93.40% |  |  | 89.00% |

## Gates

| Gate | Value | Limit | |
|---|---|---|---|
| cascade_accuracy_vs_llm_min | -0.0014 | -0.005 | pass |
| llm_calls_saved_min | 0.7382 | 0.5 | pass |
| ece_after_max | 0.0329 | 0.05 | pass |
| active_learning_gain_min | 0.0247 | 0.0 | pass |
| drift_alert_lag_days_max | 0 | 1 | pass |
| drift_retraining_gain_min | 0.0287 | 0.02 | pass |
