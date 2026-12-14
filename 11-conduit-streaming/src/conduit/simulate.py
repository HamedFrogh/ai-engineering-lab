"""A clickstream with the faults real pipelines see: network jitter, phones that come back online
minutes later, producer retries that send the same event twice, malformed records, and a schema
rollout halfway through the hour.

Events are partitioned by user (so one user's events stay in order on one partition) and written
to each partition in the order they would arrive, not the order they happened.
"""

from __future__ import annotations

import random
from pathlib import Path

from .log import Log, partition_for
from .schema import KINDS, REGIONS

DURATION_MS = 3_600_000


def simulate(
    root: str | Path,
    n_events: int = 100_000,
    partitions: int = 4,
    n_users: int = 5_000,
    offline_rate: float = 0.04,
    duplicate_rate: float = 0.02,
    malformed_rate: float = 0.004,
    seed: int = 11,
) -> dict:
    rng = random.Random(seed)
    home = {f"u{i:05d}": rng.choice(REGIONS) for i in range(n_users)}
    users = list(home)
    per_partition: list[list[tuple[int, int, dict]]] = [[] for _ in range(partitions)]
    injected = {"events": n_events, "offline": 0, "duplicates": 0, "malformed": 0, "schema_v2": 0}
    seq = 0

    def put(user: str, arrival: int, value: object) -> None:
        nonlocal seq
        per_partition[partition_for(user, partitions)].append((arrival, seq, {"arrival": arrival, "value": value}))
        seq += 1

    for i in range(n_events):
        # Traffic is heavier in the second half of the hour.
        ts = int(DURATION_MS * (rng.random() ** 0.8))
        user = rng.choice(users)
        kind = rng.choices(KINDS, weights=[80, 14, 6])[0]
        amount = int(rng.lognormvariate(8.0, 0.8)) if kind == "purchase" else 0
        value: dict = {
            "event_id": f"e{i:07d}",
            "user": user,
            "kind": kind,
            "amount_cents": amount,
            "ts": ts,
            "region": home[user],
            "schema": 1,
        }
        # The v2 producer (currency, device) rolls out gradually over the hour.
        if rng.random() < ts / DURATION_MS:
            value["schema"] = 2
            value["currency"] = rng.choices(["USD", "EUR", "GBP"], weights=[60, 30, 10])[0]
            value["device"] = rng.choice(["web", "ios", "android"])
            injected["schema_v2"] += 1
        if rng.random() < offline_rate:
            delay = rng.randint(15_000, 600_000)  # a phone that was offline
            injected["offline"] += 1
        else:
            delay = int(rng.expovariate(1 / 400)) + rng.randint(0, 300)  # ordinary network jitter
        arrival = ts + delay
        put(user, arrival, value)
        if rng.random() < duplicate_rate:  # the producer retried after a timeout
            put(user, arrival + rng.randint(50, 8_000), dict(value))
            injected["duplicates"] += 1

    n_bad = int(n_events * malformed_rate)
    for j in range(n_bad):
        user = rng.choice(users)
        ts = rng.randrange(DURATION_MS)
        good = {
            "event_id": f"bad{j:05d}",
            "user": user,
            "kind": "view",
            "amount_cents": 0,
            "ts": ts,
            "region": home[user],
            "schema": 1,
        }
        flaw = j % 6
        if flaw == 0:
            del good["user"]
        elif flaw == 1:
            good["amount_cents"] = -500
        elif flaw == 2:
            good["kind"] = "refund"
        elif flaw == 3:
            good["ts"] = "2026-12-14T10:00:00Z"
        elif flaw == 4:
            good = {**good, "schema": 2, "currency": "JPY"}
        else:
            good["schema"] = 7
        put(user, ts + rng.randint(0, 2_000), good)
        injected["malformed"] += 1

    log = Log(root, partitions=partitions)
    for p, recs in enumerate(per_partition):
        recs.sort(key=lambda r: (r[0], r[1]))
        log.append(p, [r[2] for r in recs])
    injected["records"] = sum(len(r) for r in per_partition)
    return injected
