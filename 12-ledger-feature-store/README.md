# Ledger: a feature store that serves the same values a model was trained on

Most models that look great offline and disappoint in production were not trained on the data
they are served. Training sets get built by joining feature tables on the wrong timestamp, so
they quietly include information that was not available yet at prediction time, while the live
system only sees what has actually landed. Ledger is a small feature store built around one
promise: the value a model sees for a customer at 14:05 in training is exactly the value the
online store would have returned at 14:05. It declares features once, builds training sets with
a point-in-time join that respects when each source really becomes visible, serves the same
features online with a separate engine, and proves the two agree.

The benchmark trains one churn-style model ("will this customer order in the next 7 days?") on
six months of a simulated food-delivery app, building the training set three ways:

| Training set built with | Offline AUC | Production AUC | What happened |
|---|---|---|---|
| **Point-in-time (Ledger)** | **0.7959** | **0.7959** | every one of 29,539 test rows got the exact values the online store served |
| Joined on event time | 0.8231 | 0.7914 | looked 0.027 better offline, was 0.0045 worse in production: 46.6% of rows had values that were not available yet |
| Today's snapshot | 0.6844 | 0.6086 | every row wrong, 0.19 AUC lost in production |

The leaky pipeline is the dangerous one: it would win the offline comparison and ship.

All numbers come from [`artifacts/report.md`](artifacts/report.md). `ledger experiment --write`
rebuilds it in about 10 seconds, and CI reruns it and fails if any of 8 gates is missed.

## Sample output

The leak on one row. Customer 26 at 02:06 on day 125, who places an order at 20:24 that evening:

```text
$ ledger features 26 --day 125.0875                 # point in time
orders_7d                  0.00
days_since_order          15.59
rollup_orders_3d           0.00
rollup_sessions_3d         2.00

$ ledger features 26 --day 125.0875 --mode event_time
orders_7d                  0.00
days_since_order          15.59
rollup_orders_3d           1.00     <- tonight's order, 18 hours before it happens
rollup_sessions_3d         7.00
```

The nightly rollup stamps each row with the start of the day it summarises, so a join on that
timestamp hands the model the rest of today, including the order it is meant to predict.

```text
$ ledger train && ledger serve &
$ curl -s -X POST localhost:8000/v1/events -H 'content-type: application/json' \
    -d '{"source": "orders", "customer": 7, "ts": 15552060, "fields": {"amount_cents": 2500}}'
{"visible":true,"visible_at":15552060,"clock":15552060,"pending":0}    # orders count at once
$ curl -s -X POST localhost:8000/v1/events -H 'content-type: application/json' \
    -d '{"source": "tickets", "customer": 7, "ts": 15552120}'
{"visible":false,"visible_at":15645600,"clock":15552060,"pending":1}   # waits for the 02:00 load
$ curl -s localhost:8000/v1/score/7
{"customer":7,"at":15552060,"p_order_next_7d":0.5323}
```

## Architecture

```text
                   feature definitions (registry.py): sources, aggregates, derive()
                         │                                        │
       ┌─────────────────┴──────────────┐          ┌──────────────┴──────────────────┐
       │ offline engine (offline.py)    │          │ online engine (online.py)       │
       │ sorted arrays + binary search  │          │ per-customer 30-day buffers     │
       │ as-of join on AVAILABLE time:  │          │ events ingested in the order    │
       │   visible = available_at <= t  │          │ they become visible; reads      │
       │   window  = happened_at in     │          │ aggregate at request time       │
       │             (t - w, t]         │          │                                 │
       └─────────────────┬──────────────┘          └──────────────┬──────────────────┘
               training sets, time travel                 /v1/features, /v1/score
                         └───────── consistency check: equal on every test row ─┘
```

- **Sources declare freshness.** Orders stream in at once, sessions arrive in hourly batches,
  tickets and the daily rollup land at 02:00 the next day. Every row carries both when it
  happened and when it became visible, and a data contract rejects a source whose availability
  goes backwards.
- **One definition, two engines.** Aggregates (counts, sums, last-seen) and the `derive()` step
  that turns them into model features are declared once. The offline engine answers 68,000
  as-of rows in under 0.1 s with binary search; the online engine keeps small per-customer
  buffers and answers a read in about 80 µs. They share definitions, not code paths, so the
  consistency check means something.
- **Replay, not assumptions.** "Production AUC" is measured by replaying all 864,404 events in
  availability order and asking the online store for each test row at its own time, the way a
  live system would have.
- **Time travel.** `ledger features --day` and `/v1/as-of` return any customer's features as of
  any past moment.

## Quickstart

```bash
cd 12-ledger-feature-store
pip install -e ".[dev]"
pytest                                  # 12 tests
ledger registry                         # sources, aggregates, features, and a validity check
ledger features 26 --day 125.0875       # time travel; add --mode event_time to see the leak
ledger experiment --write               # the benchmark and report
ledger train && ledger serve            # GET /v1/features/{id}, /v1/score/{id}, /v1/as-of/{id}?day=
                                        # POST /v1/events, POST /v1/clock, GET /metrics
```

Everything runs offline; no services or keys.

## Stack

Python 3.11+, NumPy (vectorised as-of joins), scikit-learn (gradient boosting, metrics),
FastAPI, pytest, Ruff, GitHub Actions (tests on 3.11 and 3.13, the leakage benchmark as a gate,
and a smoke test of the running service).

## Limits

- In-memory and single-process. A production store would keep the offline side in a warehouse
  (as-of joins in SQL or Spark) and the online side in Redis or DynamoDB, with a materialisation
  job between them.
- Window aggregates are recomputed from buffers on every read. That is fast for tens of events
  per customer; heavy users would need pre-aggregated tiles.
- The data is simulated. The source delays (stream, hourly batch, nightly load) and the
  start-of-day timestamp on the rollup are modelled on common pipelines, but the effect sizes
  come from the simulation.
- The posted-event API updates only the online store; the offline store is built from the
  simulated history.
