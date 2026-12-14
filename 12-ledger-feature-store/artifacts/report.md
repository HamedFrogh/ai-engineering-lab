# Ledger benchmark

Six simulated months of a food-delivery app: 4,000 customers, 81,078 orders, 530,210 app sessions, 6,049 support tickets and 287,124 nightly rollup rows. Label: will the customer order in the next 7 days (45% do). Train on 34,258 weekly prediction times before day 113, test on 29,539 from day 120.

Offline = scored with features built the same way as the training set. Production = scored with what the online store really served at each prediction time, replayed event by event.

| Training set built with | Offline AUC | Production AUC | Gap | Test rows with features unlike served |
|---|---|---|---|---|
| point-in-time (Ledger) | 0.7959 | 0.7959 | +0.0000 | 0.0% |
| joined on event time | 0.8231 | 0.7914 | +0.0317 | 46.6% |
| today's snapshot | 0.6844 | 0.6086 | +0.0758 | 100.0% |

Where the event-time join goes wrong (share of test rows whose value differs from what was served): rollup_sessions_3d 46.5%, rollup_orders_3d 10.9%, sessions_1d 1.7%, sessions_7d 1.7%.

## Freshness (from available-at minus happened-at)

| Source | Median delay | Worst delay |
|---|---|---|
| orders | 0.0 h | 0.0 h |
| sessions | 0.5 h | 1.0 h |
| tickets | 8.94 h | 26.0 h |
| daily_rollup | 26.0 h | 26.0 h |

## Speed

- Offline point-in-time join: 67,938 rows x 14 aggregates in 101 ms (671,236 rows/s).
- Online reads: p50 84.6 µs, p99 243.8 µs over 29,539 reads, with 864,404 events ingested in availability order.

## Gates

- PASS: training values identical to served values
- PASS: offline AUC predicts production AUC (gap <= 0.005)
- PASS: event-time join leaks (offline AUC >= 0.01 above production)
- PASS: leaky pipeline wins offline but loses in production
- PASS: snapshot join costs >= 0.05 AUC in production
- PASS: feature definitions valid
- PASS: online read p99 under 2 ms
- PASS: offline join >= 100,000 rows/s
