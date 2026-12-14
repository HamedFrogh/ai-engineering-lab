"""A synthetic peer-to-peer payments app, with fraud rings hidden among ordinary users.

Ordinary users join over 120 days, belong to friend circles, send each other money, and sometimes share a
phone with family. Fraud rings join in bursts: a handful of accounts on a few shared devices (emulators),
moving money along a chain to a cash-out account, with some victims sending them money first.

The hard part is deliberate: about half of the ring members are *camouflaged*, with account-level behaviour
drawn from the same distribution as ordinary users. Nothing about them alone gives them away; only their
connections do. Families sharing a phone are the innocent look-alike that a crude "shared device" rule
flags.

Everything is seeded, so every number in the report can be rebuilt.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

DAYS = 120
FEATURES = (
    "account_age_days",
    "n_devices",
    "transfers_out",
    "transfers_in",
    "mean_amount",
    "max_amount",
    "night_share",
    "counterparties",
    "in_out_ratio",
    "disposable_email",
    "phone_verified",
    "id_verified",
)


@dataclass
class World:
    created: np.ndarray  # day each account joined
    is_fraud: np.ndarray  # 1 for ring members
    camouflaged: np.ndarray  # ring members whose own behaviour looks ordinary
    ring: np.ndarray  # ring id, -1 for ordinary accounts
    X: np.ndarray  # (n, len(FEATURES)) account-level features
    device_edges: np.ndarray  # (m, 2) account, device
    transfers: np.ndarray  # (k, 4) sender, receiver, day, amount

    @property
    def n(self) -> int:
        return len(self.created)


def simulate(n_users: int = 20000, n_rings: int = 110, seed: int = 0) -> World:
    rng = np.random.default_rng(seed)
    created = np.sort(rng.uniform(0, DAYS, n_users))
    # friend circles of 5-30 users who joined at similar times
    circle = np.zeros(n_users, np.int64)
    i, c = 0, 0
    while i < n_users:
        size = int(rng.integers(5, 31))
        circle[i : i + size] = c
        i += size
        c += 1
    devices = []
    first_dev = np.zeros(n_users, np.int64)
    next_dev = 0
    for a in range(n_users):
        first_dev[a] = next_dev
        for _ in range(1 if rng.random() < 0.8 else 2):
            devices.append((a, next_dev))
            next_dev += 1
    # families: 10% of users share a phone with 1-3 people of their circle, and shared devices in shops and
    # internet cafes are used by 10-40 strangers each (the innocent look-alikes)
    for _ in range(n_users // 500):
        for b in rng.choice(n_users, int(rng.integers(10, 41)), replace=False):
            devices.append((int(b), next_dev))
        next_dev += 1
    fam = rng.choice(n_users, int(0.10 * n_users), replace=False)
    for a in fam:
        mates = np.where(circle == circle[a])[0]
        for b in rng.choice(mates, min(len(mates), int(rng.integers(1, 4))), replace=False):
            if b != a:
                devices.append((int(b), int(first_dev[a])))
    # ordinary transfers: mostly within the circle, some anywhere
    transfers = []
    for a in range(n_users):
        k = rng.poisson(6)
        mates = np.where(circle == circle[a])[0]
        for _ in range(k):
            b = int(rng.choice(mates)) if rng.random() < 0.8 else int(rng.integers(0, n_users))
            if b == a:
                continue
            day = rng.uniform(max(created[a], created[b]), DAYS)
            transfers.append((a, b, day, float(rng.lognormal(3.2, 0.9))))

    ring_of = -np.ones(n_users, np.int64)
    is_fraud = np.zeros(n_users, np.int64)
    camo = np.zeros(n_users, np.int64)
    created_l, ring_l, fraud_l, camo_l = [created], [ring_of], [is_fraud], [camo]
    n = n_users
    for r in range(n_rings):
        size = int(rng.integers(4, 13))
        start = rng.uniform(5, DAYS - 10)
        members = np.arange(n, n + size)
        n += size
        created_l.append(start + rng.uniform(0, 3, size))
        ring_l.append(np.full(size, r))
        fraud_l.append(np.ones(size, np.int64))
        camo_l.append((rng.random(size) < 0.5).astype(np.int64))
        pool = list(range(next_dev, next_dev + int(rng.integers(1, 4))))
        next_dev += len(pool)
        for m in members:
            shares = rng.random() < 0.5  # half use a shared ring device, the rest only phones of their own
            if shares:
                for d in rng.choice(pool, int(rng.integers(1, len(pool) + 1)), replace=False):
                    devices.append((int(m), int(d)))
            if not shares or rng.random() < 0.4:
                devices.append((int(m), next_dev))
                next_dev += 1
        quiet = camo_l[-1]
        # victims pay ring members; money then moves along the chain to a cash-out account. Camouflaged
        # members move ordinary-looking amounts and add cover payments to random users.
        for j, m in enumerate(members):
            mu, sd = (3.2, 0.9) if quiet[j] else (4.6, 0.5)
            for v in rng.choice(n_users, int(rng.integers(1, 4)), replace=False):
                transfers.append((int(v), int(m), start + rng.uniform(3, 10), float(rng.lognormal(mu, sd))))
            if quiet[j]:
                for b in rng.choice(n_users, rng.poisson(4), replace=False):
                    transfers.append((int(m), int(b), start + rng.uniform(3, 15), float(rng.lognormal(3.2, 0.9))))
        chain = rng.permutation(members)
        for a, b in itertools.pairwise(chain):
            mu, sd = (3.2, 0.9) if camo_l[-1][a - members[0]] else (4.8, 0.5)
            for _ in range(int(rng.integers(1, 4))):
                transfers.append((int(a), int(b), start + rng.uniform(3, 12), float(rng.lognormal(mu, sd))))
    created = np.concatenate(created_l)
    ring_of = np.concatenate(ring_l)
    is_fraud = np.concatenate(fraud_l)
    camo = np.concatenate(camo_l)
    dev = np.array(devices, np.int64)
    tx = np.array(transfers, np.float64)
    X = _features(rng, created, is_fraud, camo, dev, tx)
    return World(created, is_fraud, camo, ring_of, X, dev, tx)


def _features(rng, created, is_fraud, camo, dev, tx) -> np.ndarray:
    n = len(created)
    s, r, amt = tx[:, 0].astype(int), tx[:, 1].astype(int), tx[:, 3]
    out_c = np.bincount(s, minlength=n).astype(float)
    in_c = np.bincount(r, minlength=n).astype(float)
    sum_out = np.bincount(s, amt, minlength=n)
    sum_in = np.bincount(r, amt, minlength=n)
    total = out_c + in_c
    mean_amt = (sum_out + sum_in) / np.maximum(total, 1)
    max_amt = np.zeros(n)
    np.maximum.at(max_amt, s, amt)
    np.maximum.at(max_amt, r, amt)
    pairs = np.unique(np.concatenate([tx[:, :2], tx[:, 1::-1]]).astype(int), axis=0)
    counterparties = np.bincount(pairs[:, 0], minlength=n).astype(float)
    n_dev = np.bincount(dev[:, 0], minlength=n).astype(float)
    age = 120 - created
    # behaviour signals: obvious fraudsters differ, camouflaged ones are drawn like everyone else
    loud = (is_fraud == 1) & (camo == 0)
    night = np.clip(rng.beta(2, 8, n) + loud * rng.uniform(0.15, 0.4, n), 0, 1)
    disposable = (rng.random(n) < np.where(loud, 0.45, 0.06)).astype(float)
    phone = (rng.random(n) < np.where(loud, 0.5, 0.85)).astype(float)
    idv = (rng.random(n) < np.where(loud, 0.35, 0.6)).astype(float)
    ratio = (sum_in + 1) / (sum_out + 1)
    return np.column_stack(
        [age, n_dev, out_c, in_c, mean_amt, max_amt, night, counterparties, ratio, disposable, phone, idv]
    ).astype(np.float64)
