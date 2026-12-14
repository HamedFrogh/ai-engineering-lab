"""Real customer-support messages: the Banking77 dataset.

Banking77 (Casanueva et al., 2020, PolyAI, CC BY 4.0) has 13,083 real online-banking customer queries
labelled with 77 fine-grained intents, such as ``card_arrival``, ``pending_transfer`` and
``wrong_exchange_rate_for_cash_withdrawal``. Many intents differ by a single detail, which makes it a
good stand-in for a real support queue. The CSV files are vendored in ``data/banking77`` with
attribution, and their checksums are verified on load.

For the drift simulation, five intents about a "new product" (virtual and disposable cards, Apple Pay
and Google Pay) are held back: they never appear in the labelling pool or in pre-launch traffic, and
appear only after the launch day.
"""

from __future__ import annotations

import csv
import hashlib
import random
from dataclasses import dataclass
from functools import cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "banking77"
SHA256 = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}

LAUNCH_INTENTS: tuple[str, ...] = (
    "apple_pay_or_google_pay",
    "virtual_card_not_working",
    "getting_virtual_card",
    "disposable_card_limits",
    "get_disposable_virtual_card",
)


@dataclass(frozen=True)
class Example:
    text: str
    label: str  # the dataset's human label, treated as the truth


@cache
def load(split: str) -> tuple[Example, ...]:
    path = DATA_DIR / f"{split}.csv"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256[path.name]:
        raise ValueError(f"{path} does not match its recorded checksum")
    with path.open(newline="", encoding="utf-8") as f:
        return tuple(Example(row["text"].strip(), row["category"]) for row in csv.DictReader(f))


@cache
def labels() -> tuple[str, ...]:
    return tuple(sorted({e.label for e in load("train")}))


def describe(label: str) -> str:
    return label.replace("_", " ")


@dataclass
class Splits:
    pool: list[Example]  # unlabelled traffic the student learns from (labels bought from the teacher)
    val: list[Example]  # teacher-labelled, for calibration and the cascade threshold
    test: list[Example]  # human gold labels, for evaluation only (launch intents removed)
    traffic: list[list[Example]]  # a week of production traffic; launch intents appear from launch_day
    launch_day: int


def make_splits(pool_size: int, val_size: int, days: int, per_day: int, launch_day: int, seed: int) -> Splits:
    rng = random.Random(seed)
    train = list(load("train"))
    rng.shuffle(train)
    before = [e for e in train if e.label not in LAUNCH_INTENTS]
    launch = [e for e in train if e.label in LAUNCH_INTENTS]
    pool, val = before[:pool_size], before[pool_size : pool_size + val_size]
    reservoir = before[pool_size + val_size :]
    if len(reservoir) < days * per_day:
        raise ValueError("not enough data for that much traffic; lower per_day or pool_size")
    traffic = []
    for d in range(days):
        day = reservoir[d * per_day : (d + 1) * per_day]
        if d >= launch_day:
            # After the launch, about 1 in 8 messages is about the new product.
            n_new = per_day // 8
            day = day[: per_day - n_new] + rng.sample(launch, n_new)
            rng.shuffle(day)
        traffic.append(day)
    test = [e for e in load("test") if e.label not in LAUNCH_INTENTS]
    return Splits(pool, val, test, traffic, launch_day)
