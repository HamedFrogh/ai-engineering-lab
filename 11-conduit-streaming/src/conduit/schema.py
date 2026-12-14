"""A small schema registry with FULL compatibility checks, validation and upcasting.

Producers tag every record with the schema version they wrote. The processor validates each
record against that version, sends anything invalid to the dead-letter table with a reason, and
upcasts valid records to the latest version by filling defaults, so the windowing code only ever
sees one shape.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

KINDS = ["view", "cart", "purchase"]
REGIONS = ["us-east", "us-west", "eu-west", "eu-central", "ap-south", "ap-east"]
# Fixed rates in percent of a US dollar, so revenue is exact integer cents.
RATES = {"USD": 100, "EUR": 108, "GBP": 127}

V1 = {
    "event_id": {"type": "str", "required": True},
    "user": {"type": "str", "required": True},
    "kind": {"type": "enum", "values": KINDS, "required": True},
    "amount_cents": {"type": "int", "min": 0, "required": True},
    "ts": {"type": "int", "min": 0, "required": True},
    "region": {"type": "enum", "values": REGIONS, "required": True},
}
V2 = {
    **V1,
    "currency": {"type": "str", "required": False, "default": "USD"},
    "device": {"type": "enum", "values": ["web", "ios", "android"], "required": False, "default": "web"},
}


class IncompatibleSchema(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass(frozen=True, slots=True)
class Event:
    event_id: str
    user: str
    kind: str
    usd_cents: int
    ts: int
    region: str


def compatibility_problems(old: dict, new: dict) -> list[str]:
    """FULL compatibility: readers on either version can read data written with the other."""
    problems = []
    for name, spec in new.items():
        if name not in old:
            if spec.get("required", False) or "default" not in spec:
                problems.append(f"new field '{name}' needs a default so old records stay readable")
            continue
        o = old[name]
        if o["type"] != spec["type"]:
            problems.append(f"field '{name}' changes type from {o['type']} to {spec['type']}")
        elif spec["type"] == "enum" and not set(o["values"]) <= set(spec["values"]):
            problems.append(f"field '{name}' drops allowed values {sorted(set(o['values']) - set(spec['values']))}")
    for name, spec in old.items():
        if name not in new and "default" not in spec:
            problems.append(f"removing field '{name}' breaks readers that require it")
    return problems


class Registry:
    def __init__(self) -> None:
        self.versions: dict[int, dict] = {1: V1, 2: V2}

    @property
    def latest(self) -> int:
        return max(self.versions)

    def register(self, fields: dict) -> int:
        problems = compatibility_problems(self.versions[self.latest], fields)
        if problems:
            raise IncompatibleSchema(problems)
        version = self.latest + 1
        self.versions[version] = copy.deepcopy(fields)
        return version

    def decode(self, raw: object) -> tuple[Event | None, str]:
        """Return (event, "") or (None, reason)."""
        if not isinstance(raw, dict):
            return None, "not an object"
        version = raw.get("schema")
        if not isinstance(version, int) or isinstance(version, bool) or version not in self.versions:
            return None, f"unknown schema version {version!r}"
        fields = self.versions[version]
        for name, spec in fields.items():
            if name not in raw:
                if spec.get("required", False):
                    return None, f"missing field '{name}'"
                continue
            reason = _check(name, raw[name], spec)
            if reason:
                return None, reason
        # Upcast to the latest version: fill every default the writer did not know about.
        record = {}
        for name, spec in self.versions[self.latest].items():
            if name in raw:
                record[name] = raw[name]
            elif "default" in spec:
                record[name] = spec["default"]
        currency = record.get("currency", "USD")
        if currency not in RATES:
            return None, f"unknown currency {currency!r}"
        usd = record["amount_cents"] * RATES[currency] // 100
        return Event(record["event_id"], record["user"], record["kind"], usd, record["ts"], record["region"]), ""


def _check(name: str, value: object, spec: dict) -> str:
    kind = spec["type"]
    if kind == "str":
        if not isinstance(value, str) or not value:
            return f"field '{name}' must be a non-empty string"
    elif kind == "int":
        if not isinstance(value, int) or isinstance(value, bool):
            return f"field '{name}' must be an integer"
        if "min" in spec and value < spec["min"]:
            return f"field '{name}' must be >= {spec['min']}"
    elif kind == "enum" and value not in spec["values"]:
        return f"field '{name}' has unknown value {value!r}"
    return ""
