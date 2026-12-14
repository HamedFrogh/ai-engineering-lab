# Switchyard benchmark report

600 requests from 3 tenants, one every 0.5s of simulated time (seed 7). The primary provider is down from t=100s to t=160s, and returns random 429s on 4.0% of calls (2.0% for the backup). 45.0% of questions are one-offs; the rest repeat with paraphrases and near-misses.

## Gate (full configuration)

| Check | Result | Threshold | Pass |
|---|---|---|---|
| availability | 100.0% | >= 99.5% | yes |
| cost_savings | 80.5% | >= 50.0% | yes |
| routing_accuracy | 96.0% | >= 85.0% | yes |
| p95_latency_s | 3.8 | <= 4 | yes |
| wrong_cache_hits | 0 | <= 0 | yes |
| cross_tenant_cache_hits | 0 | <= 0 | yes |
| pii_leaks | 0 | <= 0 | yes |
| budget_overruns | 0 | <= 0 | yes |

## Traffic

- Admitted: 566 of 600. Turned away by policy: budget_exceeded 8, rate_limit_requests 26.
- Served: 566. Upstream failures: none.
- Cache: 180 exact and 22 normalized hits (35.7% of served), 0 wrong, 0 across tenants.
- Routing: 502 auto-routed requests, 96.0% matched the hand label.
- Resilience: 91 requests served by a fallback model, circuit opened 8 times, 390 upstream calls in total.
- Spend: $0.3090 vs $1.5874 for the same traffic on the strongest model with no cache (80.5% saved). By tenant: acme $0.2647, globex $0.0251, initech $0.0191.

## Ablation: what each feature buys

| Configuration | Served | Availability | p95 latency | Cache hits | Cost per 1k served | Saved vs baseline |
|---|---|---|---|---|---|---|
| full | 566 | 100.0% | 3.80s | 35.7% | $0.546 | 80.5% |
| no cache | 560 | 100.0% | 3.82s | 0.0% | $0.760 | 72.9% |
| no routing (always smart) | 512 | 100.0% | 4.55s | 35.4% | $1.745 | 37.7% |
| no fallback | 475 | 83.2% | 3.46s | 39.4% | $0.451 | 83.9% |
| none (single model, no cache) | 395 | 78.1% | 3.88s | 0.0% | $2.580 | 7.1% |

Availability counts requests that passed policy (rate limits, budgets). Turning routing off sends everything to the strong model, so tenants hit their budgets sooner and fewer requests are served.

Result: all checks passed.
