# Conduit benchmark

One simulated hour: 100,000 events from 5,000 users in 4 partitions, 102,416 records after faults. Injected: 3,907 events from phones that were offline 15 s to 10 min, 2,016 producer retries, 400 malformed records, and a schema v2 rollout (55,501 events).

## Crashes

Each run is a real process killed with os._exit(137) after a set number of batches, six times, then restarted from its last checkpoint.

| Guarantee | Kills | Tumbling events counted | Truth | Error | Windows wrong | Same as uncrashed run |
|---|---|---|---|---|---|---|
| at-most-once | 6 | 97,144 | 100,000 | -2,856 | 247 of 744 | no |
| at-least-once | 6 | 104,444 | 100,000 | +4,444 | 134 of 744 | no |
| exactly-once | 6 | 100,000 | 100,000 | +0 | 0 of 744 | yes |

## Event time

- Windows emitted: 744, of which 653 were re-emitted because a late but allowed event changed them.
- Late beyond the 120 s allowed lateness, sent to the late table: 2,376 (1-minute windows), 7,981 window slots (5-minute windows, every minute).
- Every window checked against a batch recomputation: 0 of 744 differ once late events are added back.
- Bucketing by arrival time instead: 4.7% of events land in the wrong minute and per-minute counts are off by 2.0% in total.
- Duplicates dropped: 2,016. Dead letters: 400. Most event ids remembered at once: 32,675 of 100,000.

## Cost of checkpoints (exactly-once)

| Checkpoint every | Records/s | Most records replayed after a crash |
|---|---|---|
| 1 batches (500 records) | 13,178 | 500 |
| 5 batches (2,500 records) | 31,845 | 2,500 |
| 25 batches (12,500 records) | 46,123 | 12,500 |

## Schema changes (FULL compatibility)

- add optional field with default: accepted
- drop required field 'region': rejected: removing field 'region' breaks readers that require it
- change 'amount_cents' to string: rejected: field 'amount_cents' changes type from int to str
- add required field without default: rejected: new field 'session' needs a default so old records stay readable

## Gates

- PASS: exactly-once results identical after 6 kills
- PASS: every event in its window or the late table
- PASS: distinct users exact
- PASS: at-least-once double counts (crash test bites)
- PASS: at-most-once loses events (crash test bites)
- PASS: every duplicate dropped, every bad record dead-lettered
- PASS: processing-time buckets visibly wrong (>= 1%)
- PASS: dedupe state bounded (<= 50% of ids)
- PASS: throughput >= 5,000 records/s at the default checkpoint
- PASS: breaking schema changes rejected
