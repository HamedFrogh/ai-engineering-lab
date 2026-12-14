"""HTTP API: produce events, read window results, evolve the schema, and scrape metrics.

Every POST of events is appended durably to the log and processed before the call returns, with
exactly-once commits after every batch, so a result you read has already survived a crash.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .log import Log, partition_for
from .processor import Config, Processor
from .schema import IncompatibleSchema
from .sink import Sink
from .windows import OPS


class Events(BaseModel):
    events: list[dict] = Field(..., min_length=1, max_length=10_000)


class SchemaIn(BaseModel):
    fields: dict


def create_app(data_dir: str | Path, partitions: int = 4, idle_timeout_s: float | None = 30.0) -> FastAPI:
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    log = Log(root / "log", partitions=partitions)
    sink = Sink(root / "results.db")
    cfg = Config(mode="exactly_once", checkpoint_every=1, idle_timeout_s=idle_timeout_s)
    proc = Processor(log, sink, cfg)
    lock = threading.Lock()
    produced = {"records": 0}
    app = FastAPI(title="Conduit", version="0.1.0")

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    @app.post("/v1/events")
    def post_events(body: Events) -> dict:
        now = int(time.time() * 1000)
        by_partition: dict[int, list[dict]] = {}
        for e in body.events:
            user = e.get("user") if isinstance(e.get("user"), str) else ""
            by_partition.setdefault(partition_for(user, log.partitions), []).append({"arrival": now, "value": e})
        with lock:
            before = dict(proc.counters, late=dict(proc.counters["late"]))
            for p, recs in by_partition.items():
                log.append(p, recs)
            produced["records"] += len(body.events)
            while proc.step():
                pass
            after = proc.counters
            return {
                "accepted": len(body.events),
                "valid": after["valid"] - before["valid"],
                "duplicates": after["duplicates"] - before["duplicates"],
                "dead_letters": after["dead_letters"] - before["dead_letters"],
                "late": {op: n - before["late"].get(op, 0) for op, n in after["late"].items()},
                "watermark_ms": proc.wm,
            }

    @app.get("/v1/windows")
    def windows(op: str = "tumbling_1m", key: str | None = None) -> dict:
        if op not in OPS:
            raise HTTPException(404, f"unknown window '{op}', try one of {sorted(OPS)}")
        with lock:
            return {"op": op, "windows": sink.windows(op, key)}

    @app.get("/v1/stats")
    def stats() -> dict:
        with lock:
            return {**proc.stats(), **{"stored": sink.counts()}}

    @app.post("/v1/schemas")
    def register(body: SchemaIn) -> dict:
        with lock:
            try:
                version = proc.registry.register(body.fields)
            except IncompatibleSchema as e:
                raise HTTPException(409, {"error": "incompatible schema", "problems": e.problems}) from e
            return {"version": version}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        with lock:
            c = proc.counters
            lines = [
                "# TYPE conduit_records_total counter",
                f"conduit_records_total {c['records']}",
                "# TYPE conduit_duplicates_total counter",
                f"conduit_duplicates_total {c['duplicates']}",
                "# TYPE conduit_dead_letters_total counter",
                f"conduit_dead_letters_total {c['dead_letters']}",
                "# TYPE conduit_windows_emitted_total counter",
                f"conduit_windows_emitted_total {c['emitted']}",
                "# TYPE conduit_late_events_total counter",
            ]
            lines += [f'conduit_late_events_total{{op="{op}"}} {c["late"].get(op, 0)}' for op in OPS]
            lines += [
                "# TYPE conduit_watermark_ms gauge",
                f"conduit_watermark_ms {proc.wm if proc.wm is not None else -1}",
                "# TYPE conduit_open_windows gauge",
                f"conduit_open_windows {len(proc.windows)}",
            ]
            return "\n".join(lines) + "\n"

    return app
