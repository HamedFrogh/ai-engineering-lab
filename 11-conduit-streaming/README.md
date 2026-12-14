# Conduit: a stream processor that stays correct when things go wrong

Real-time dashboards, fraud rules and billing all run on event streams, and event streams are
messy: phones send events minutes late, producers retry and send the same event twice, a bad
release ships malformed records, a new schema rolls out halfway through the day, and the
processor itself gets killed and restarted. Conduit is an event-time stream processor written
from scratch in plain Python that handles each of these on purpose, and proves it: it kills real
processes six times mid-run under three delivery guarantees and checks every window against a
batch recomputation of the same hour.

| What | Result (one simulated hour: 100,000 events, 102,416 records, 4 partitions) |
|---|---|
| Exactly-once, killed 6 times and restarted | **100,000 of 100,000** events counted; all 744 windows identical to a run that never crashed |
| At-least-once, same 6 kills | **+4,444** events counted twice (134 windows wrong) |
| At-most-once, same 6 kills | **-2,856** events lost (247 windows wrong) |
| Late data | 2,376 events past the 2-minute allowed lateness go to a late table instead of vanishing; 653 windows re-emitted with late-but-allowed events; **0 of 744** windows differ from the batch truth once late events are added back |
| Event time vs arrival time | bucketing by arrival puts **4.7%** of events in the wrong minute |
| Duplicates and bad records | all 2,016 retries dropped, all 400 malformed records dead-lettered with a reason |
| Throughput (exactly-once, one core) | 31,845 records/s checkpointing every 2,500 records; 13,178 every 500; 46,123 every 12,500 |

All numbers come from [`artifacts/report.md`](artifacts/report.md). `conduit bench --write`
rebuilds it in about 30 seconds, and CI reruns it and fails if any of 10 gates is missed.

## Sample output

```text
$ conduit serve --port 8000 &
$ curl -s -X POST localhost:8000/v1/events -H 'content-type: application/json' -d '{"events": [
    {"event_id": "a", "user": "u1", "kind": "view", "amount_cents": 0, "ts": 1000, "region": "eu-west", "schema": 1},
    {"event_id": "b", "user": "u1", "kind": "purchase", "amount_cents": 1000, "ts": 20000, "region": "eu-west", "schema": 2, "currency": "EUR"},
    {"event_id": "b", "user": "u1", "kind": "purchase", "amount_cents": 1000, "ts": 20000, "region": "eu-west", "schema": 2, "currency": "EUR"},
    {"event_id": "broken", "schema": 1}]}'
{"accepted":4,"valid":2,"duplicates":1,"dead_letters":1,"late":{},"watermark_ms":15000}

# An event 11 min 40 s into the hour moves the watermark past the first minute, so that window fires.
$ curl -s 'localhost:8000/v1/windows?op=tumbling_1m&key=eu-west'
{"op":"tumbling_1m","windows":[{"op":"tumbling_1m","key":"eu-west","start":0,"end":60000,
  "events":2,"purchases":1,"revenue_cents":1080,"users":1,"version":1}]}

# An event from the first minute arriving now is past the allowed lateness: it goes to the late table.
{"accepted":1,"valid":1,"duplicates":0,"dead_letters":0,"late":{"tumbling_1m":1,"hopping_5m":5},"watermark_ms":695000}
```

## Architecture

```text
producers ──► log (partitioned, append-only, fsync'd JSON lines; offsets = line numbers)
                │  round-robin batches of 500 records
                ▼
          ┌──────────────────────────── processor ────────────────────────────┐
          │ schema registry: validate against the writer's version,            │
          │   upcast v1 → v2, convert currency ──── invalid ──► dead letters   │
          │ dedupe by event id (remembered for 15 min of event time)           │
          │ assign event-time windows: 1-min tumbling, 5-min hopping by 1 min  │
          │ watermark = min over partitions of (max event time - 5 s);         │
          │   a partition not heard from yet holds it, an idle one releases it │
          │ fire windows the watermark passed; re-fire on late-but-allowed     │
          │ purge after 2 min allowed lateness ───── later events ──► late     │
          └────────────────────────────────────────────────────────────────────┘
                │  exactly-once: results + state + offsets in ONE transaction
                ▼
          SQLite: windows (upserts) · late · dead_letters · checkpoint
```

- **Event time, not arrival time.** Each event lands in the window it happened in. The watermark
  says "nothing older than this is still expected" and is what decides when a window is final.
- **Allowed lateness and a late table.** A fired window still accepts events for 2 minutes and is
  re-emitted with a higher version; after that its state is freed and further events are recorded
  in `late` with the window they belong to, so nothing disappears and the accounting adds up.
- **Three delivery guarantees, one switch.** The only difference is ordering: at-most-once commits
  its position before processing, at-least-once writes deltas and then checkpoints, exactly-once
  stages results and commits them with the operator state and source offsets in one SQLite
  transaction. Results are written as absolute values keyed by window, so a replay cannot double
  them.
- **Crash testing with real kills.** The benchmark runs `conduit process` as a subprocess that
  calls `os._exit(137)` at the worst moment (results written, checkpoint not yet committed), six
  times, and restarts it each time.
- **Schema evolution.** The registry enforces FULL compatibility: new fields need defaults,
  required fields cannot be removed, types and enum values cannot narrow. Rejected changes return
  409 from the API.
- **Bounded state.** Window state is freed once lateness expires and event ids are forgotten after
  15 minutes of event time; at most 32,675 ids were held at once for a 100,000-event hour.

## Quickstart

```bash
cd 11-conduit-streaming
pip install -e ".[dev]"
pytest                                   # 27 tests, a few seconds
conduit simulate --log data/log          # one messy hour of clickstream
conduit process --log data/log --db data/results.db
conduit process --log data/log --db data/crashy.db --crash-at 9   # dies with exit code 137
conduit process --log data/log --db data/crashy.db               # picks up from the checkpoint
conduit bench --write                    # the full crash benchmark and report
conduit serve --port 8000                # POST /v1/events, GET /v1/windows, POST /v1/schemas, /metrics
```

Everything runs offline with no services to install.

## Stack

Python 3.11+, standard library (sqlite3, json, zlib), FastAPI and Uvicorn for the API, pytest,
Ruff, GitHub Actions (tests on 3.11 and 3.13, the crash benchmark as a gate, and a smoke test of
the running service).

## Limits

- One processor, one machine. Partitions are read round-robin by a single worker; there is no
  rebalancing across workers the way Kafka consumer groups or Flink task slots do it.
- The log is local files and the sink is SQLite. Exactly-once relies on the results, state and
  offsets living in one database; writing to an external system would need two-phase commit or
  idempotent writes keyed the same way.
- Checkpoints are full snapshots in JSON, so their cost grows with state (mostly remembered event
  ids). Production engines use incremental checkpoints (for example RocksDB in Flink).
- The data is simulated. The faults (lateness, retries, malformed records, schema rollout) are
  modelled on real clickstreams, but their rates are chosen, not measured.
- Throughput is one Python process on one core and is meant for comparing settings, not as a
  claim about production speed.
