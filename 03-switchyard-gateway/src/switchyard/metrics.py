"""Prometheus metrics without a dependency: counters, gauges and latency histograms."""

from __future__ import annotations

import threading
from collections import defaultdict

LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0)

HELP = {
    "switchyard_requests_total": ("counter", "Requests by tenant, route, model, outcome and cache result."),
    "switchyard_tokens_total": ("counter", "Tokens billed by tenant, model and direction."),
    "switchyard_cost_usd_total": ("counter", "Spend in USD by tenant and model."),
    "switchyard_cost_saved_usd_total": ("counter", "Spend avoided by cache hits, by tenant."),
    "switchyard_upstream_attempts_total": ("counter", "Upstream calls by model and outcome."),
    "switchyard_redactions_total": ("counter", "Redacted items by tenant and kind."),
    "switchyard_circuit_open": ("gauge", "1 if a model's circuit breaker is open or half-open."),
    "switchyard_request_latency_seconds": ("histogram", "End-to-end request latency by route."),
}


def _labels(labels: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((k, str(v)) for k, v in labels.items()))


def _fmt(labels: tuple[tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    inner = ",".join('{}="{}"'.format(k, v.replace("\\", "\\\\").replace('"', '\\"')) for k, v in labels)
    return "{" + inner + "}"


class Metrics:
    def __init__(self) -> None:
        self.values: dict[str, dict[tuple, float]] = defaultdict(lambda: defaultdict(float))
        self.hist: dict[str, dict[tuple, list[float]]] = defaultdict(dict)
        self._lock = threading.Lock()

    def inc(self, name: str, amount: float = 1.0, **labels: str) -> None:
        with self._lock:
            self.values[name][_labels(labels)] += amount

    def set(self, name: str, value: float, **labels: str) -> None:
        with self._lock:
            self.values[name][_labels(labels)] = value

    def observe(self, name: str, value: float, **labels: str) -> None:
        key = _labels(labels)
        with self._lock:
            series = self.hist[name].setdefault(key, [0.0] * (len(LATENCY_BUCKETS) + 2))
            for i, bound in enumerate(LATENCY_BUCKETS):
                if value <= bound:
                    series[i] += 1
            series[-2] += 1  # count
            series[-1] += value  # sum

    def get(self, name: str, **labels: str) -> float:
        return self.values.get(name, {}).get(_labels(labels), 0.0)

    def total(self, name: str, **match: str) -> float:
        want = set(_labels(match))
        return sum(v for k, v in self.values.get(name, {}).items() if want <= set(k))

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            for name in sorted(set(self.values) | set(self.hist)):
                kind, text = HELP.get(name, ("untyped", name))
                lines.append(f"# HELP {name} {text}")
                lines.append(f"# TYPE {name} {kind}")
                for key, value in sorted(self.values.get(name, {}).items()):
                    lines.append(f"{name}{_fmt(key)} {value:g}")
                for key, series in sorted(self.hist.get(name, {}).items()):
                    for i, bound in enumerate(LATENCY_BUCKETS):
                        lines.append(f"{name}_bucket{_fmt((*key, ('le', f'{bound:g}')))} {series[i]:g}")
                    lines.append(f"{name}_bucket{_fmt((*key, ('le', '+Inf')))} {series[-2]:g}")
                    lines.append(f"{name}_count{_fmt(key)} {series[-2]:g}")
                    lines.append(f"{name}_sum{_fmt(key)} {series[-1]:g}")
        return "\n".join(lines) + "\n"
