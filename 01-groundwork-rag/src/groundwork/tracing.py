"""Request tracing: one JSON line per question, with timed spans, tokens and outcome.

The format is deliberately close to OpenTelemetry spans (name, start, duration, attributes),
so traces can be shipped to Langfuse, Phoenix or any OTLP backend later. Locally, the
`groundwork traces` command summarises them: latency percentiles, refusal and error rates,
token use and how often the fallback model had to answer.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path


@dataclass
class Span:
    name: str
    start: str
    duration_ms: float
    attributes: dict = field(default_factory=dict)


@dataclass
class Trace:
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="milliseconds"))
    question: str = ""
    outcome: str = "unknown"  # answered | refused | error
    model: str | None = None
    fell_back: bool = False
    prompt_tokens: int = 0
    output_tokens: int = 0
    duration_ms: float = 0.0
    error: str | None = None
    spans: list[Span] = field(default_factory=list)

    @contextmanager
    def span(self, name: str, **attributes) -> Iterator[dict]:
        start_wall = datetime.now(UTC).isoformat(timespec="milliseconds")
        started = time.perf_counter()
        attrs = dict(attributes)
        try:
            yield attrs
        finally:
            self.spans.append(Span(name, start_wall, round((time.perf_counter() - started) * 1000, 2), attrs))


class Tracer:
    """Appends traces to a JSONL file. Thread-safe; a no-op when path is None."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, trace: Trace) -> None:
        if self.path is None:
            return
        line = json.dumps(asdict(trace), ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def read_traces(path: Path, last: int | None = None) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # tolerate a truncated last line
    return rows[-last:] if last else rows


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100
    low, high = int(rank), min(int(rank) + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def summarize(traces: list[dict]) -> dict:
    if not traces:
        return {"requests": 0}
    durations = [t.get("duration_ms", 0.0) for t in traces]
    outcomes = Counter(t.get("outcome", "unknown") for t in traces)
    span_times: dict[str, list[float]] = {}
    for t in traces:
        for s in t.get("spans", []):
            span_times.setdefault(s["name"], []).append(s["duration_ms"])
    n = len(traces)
    return {
        "requests": n,
        "answered": outcomes.get("answered", 0),
        "refused": outcomes.get("refused", 0),
        "errors": outcomes.get("error", 0),
        "refusal_rate": round(outcomes.get("refused", 0) / n, 3),
        "error_rate": round(outcomes.get("error", 0) / n, 3),
        "fallback_rate": round(sum(1 for t in traces if t.get("fell_back")) / n, 3),
        "latency_ms": {
            "p50": round(percentile(durations, 50), 1),
            "p95": round(percentile(durations, 95), 1),
            "max": round(max(durations), 1),
        },
        "span_p50_ms": {name: round(percentile(v, 50), 1) for name, v in sorted(span_times.items())},
        "tokens": {
            "prompt_total": sum(t.get("prompt_tokens", 0) for t in traces),
            "output_total": sum(t.get("output_tokens", 0) for t in traces),
        },
        "models": dict(Counter(t["model"] for t in traces if t.get("model"))),
    }
