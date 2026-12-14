# Ember benchmark report

Machine: x86_64, 3.13.18, numpy 2.5.3. Full run. Timings are wall clock on a CPU.

## Correctness

- Largest gap between engine logits and a full recompute: 1.1e-05
- Greedy outputs identical to the no-cache baseline in every mode: 100% of 10 requests

## KV cache

No cache: 53.3 tok/s. KV cache: 614.3 tok/s (**11.54x**). Paged engine, one request: 834.6 tok/s.

## Batching (48 requests arriving together, 1264 output tokens)

| policy | tok/s | mean latency | p95 latency | mean TTFT | steps |
|---|---|---|---|---|---|
| one_at_a_time | 788.1 | 0.837 s | 1.493 s | 0.814 s | 1264 |
| static_batch_16 | 1172.7 | 0.628 s | 1.052 s | 0.495 s | 194 |
| continuous_16 | 1132.3 | 0.701 s | 1.076 s | 0.438 s | 128 |

Batching 16 at a time: **1.44x** the throughput of one at a time. With every request queued up front, continuous and static batching finish at about the same rate (0.97x): the step count drops but each step does more work.

## Requests arriving over time (64 requests, Poisson, 80% of capacity)

Simulated clock from a step cost model fitted on this machine: 1.371 ms per step plus 0.1942 ms per token.

| policy | mean latency | p95 latency | mean TTFT |
|---|---|---|---|
| static_batch_16 | 0.179 s | 0.303 s | 0.137 s |
| continuous_16 | 0.11 s | 0.234 s | 0.022 s |

Continuous batching: mean latency down **38%**, p95 down **23%**, time to first token down **84%**.

## Paged KV memory

A contiguous cache reserves 524,288 bytes per sequence for the full context. Paged blocks of 16 tokens use 301,738 on this workload (**42% less**), so 3.5 sequences fit in 1 MB instead of 2.0.

## Prefix cache (32 requests sharing a 96-token prefix)

| prefix cache | prefill tokens computed | mean TTFT | wall |
|---|---|---|---|
| off | 3621 | 0.623 s | 1.33 s |
| on | 549 | 0.184 s | 0.37 s |

Prefill work down **85%**, time to first token down **70%**.

## Speculative decoding (61,696-parameter draft, 812,288-parameter target)

| run | acceptance | tokens per target pass | tok/s | baseline tok/s | speedup |
|---|---|---|---|---|---|
| greedy_k2 | 71% | 2.4 | 920.6 | 760.7 | 1.21x |
| greedy_k4 | 57% | 3.24 | 894.8 | 760.7 | 1.18x |
| greedy_k6 | 53% | 4.07 | 749.0 | 760.7 | 0.98x |
| sampled_t0.8_k2 | 73% | 2.44 | 1011.2 | 705.5 | 1.43x |
| sampled_t0.8_k4 | 62% | 3.44 | 1042.4 | 705.5 | 1.48x |
| sampled_t0.8_k6 | 49% | 3.86 | 782.0 | 705.5 | 1.11x |

## Gates

| check | value | limit | |
|---|---|---|---|
| correctness.logits_max_abs_diff | 1.0525664163374415e-05 | <= 0.0001 | pass |
| correctness.greedy_agreement | 1.0 | >= 1.0 | pass |
| kv_cache.speedup_vs_naive | 11.54 | >= 3.0 | pass |
| batching.gain_vs_one_at_a_time | 1.44 | >= 1.2 | pass |
| online.mean_latency_cut | 0.385 | >= 0.2 | pass |
| online.ttft_cut | 0.839 | >= 0.5 | pass |
| memory.kv_saving | 0.424 | >= 0.3 | pass |
| prefix.prefill_token_cut | 0.848 | >= 0.5 | pass |
| prefix.ttft_cut | 0.705 | >= 0.2 | pass |
| speculative.tokens_per_target_call | 2.4 | >= 2.0 | pass |
| speculative.speedup | 1.21 | >= 1.0 | pass |
