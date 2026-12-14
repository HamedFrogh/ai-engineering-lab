"""HTTP API: read features and scores from the online store, post new events, and look features
up as of any past time from the offline store.

New events become visible on their source's schedule: an order right away, a session at the top
of the next hour, a ticket at 02:00 the next day. Until then they wait in a pending queue and do
not affect any feature, exactly as in production.
"""

from __future__ import annotations

import heapq
import pickle
import threading
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from .experiment import model
from .offline import OfflineStore
from .online import OnlineStore, event_stream
from .registry import AGGREGATES, DAY, FEATURES, SOURCES
from .simulate import HOUR, World, nightly, simulate

MODEL_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "model.pkl"


class EventIn(BaseModel):
    source: str
    customer: int
    ts: int
    fields: dict = {}


def visible_at(source: str, ts: int) -> int:
    if source == "orders":
        return ts
    if source == "sessions":
        return (ts // HOUR + 1) * HOUR
    return int(nightly(np.array([ts]))[0])


def train(world: World, now: int):
    off = OfflineStore(world)
    lab = world.labels
    keep = lab["t"] + 7 * DAY <= now
    x = off.features(lab["customer"][keep], lab["t"][keep], "pit")
    return model().fit(x, lab["y"][keep])


def create_app(n_customers: int = 4_000, now_day: int = 180) -> FastAPI:
    world = simulate(n_customers)
    now = now_day * DAY
    offline = OfflineStore(world)
    online = OnlineStore(world.signup_ts, world.plan_plus)
    for avail, ts, cust, source, fields in event_stream(world):
        if avail > now:
            break
        online.ingest(source, cust, ts, avail, fields)
    online.clock = max(online.clock, now)
    clf = pickle.loads(MODEL_PATH.read_bytes()) if MODEL_PATH.exists() else train(world, now)
    pending: list[tuple[int, int, int, int, str, dict]] = []
    seq = [0]
    counters = {"reads": 0, "scores": 0, "posted": 0}
    lock = threading.Lock()
    app = FastAPI(title="Ledger", version="0.1.0")

    def check(customer: int) -> None:
        if not 0 <= customer < world.customers:
            raise HTTPException(404, f"no customer {customer}")

    def release(until: int) -> None:
        while pending and pending[0][0] <= until:
            avail, _, ts, cust, source, fields = heapq.heappop(pending)
            online.ingest(source, cust, ts, avail, fields)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    @app.get("/v1/registry")
    def registry() -> dict:
        return {
            "sources": {k: {"freshness": v.freshness, "owner": v.owner} for k, v in SOURCES.items()},
            "aggregates": [a.__dict__ for a in AGGREGATES],
            "features": FEATURES,
        }

    @app.get("/v1/features/{customer}")
    def features(customer: int) -> dict:
        check(customer)
        with lock:
            counters["reads"] += 1
            return {"customer": customer, "at": online.clock, "features": online.features(customer, online.clock)}

    @app.get("/v1/score/{customer}")
    def score(customer: int) -> dict:
        check(customer)
        with lock:
            counters["scores"] += 1
            x = online.vector(customer, online.clock)
            p = float(clf.predict_proba(x[None, :])[0, 1])
            return {"customer": customer, "at": online.clock, "p_order_next_7d": round(p, 4)}

    @app.get("/v1/as-of/{customer}")
    def as_of(customer: int, day: float) -> dict:
        """Time travel: what the features were at a past time, from the offline store."""
        check(customer)
        t = int(day * DAY)
        x = offline.features(np.array([customer]), np.array([t]), "pit")[0]
        return {"customer": customer, "at": t, "features": dict(zip(FEATURES, x.tolist(), strict=True))}

    @app.post("/v1/events")
    def post_event(e: EventIn) -> dict:
        if e.source not in SOURCES or e.source == "daily_rollup":
            raise HTTPException(422, f"source must be one of orders, sessions, tickets, not {e.source!r}")
        check(e.customer)
        with lock:
            counters["posted"] += 1
            avail = max(visible_at(e.source, e.ts), online.clock)  # arriving late means visible now
            if e.source == "orders":
                release(avail)  # a new order moves time forward to when it happened
            fields = {"amount_cents": 0, "cancelled": 0, **e.fields}
            if avail <= online.clock or e.source == "orders":
                online.ingest(e.source, e.customer, e.ts, avail, fields)
                visible = True
            else:
                seq[0] += 1
                heapq.heappush(pending, (avail, seq[0], e.ts, e.customer, e.source, fields))
                visible = False
            return {"visible": visible, "visible_at": avail, "clock": online.clock, "pending": len(pending)}

    @app.post("/v1/clock")
    def advance(to: int) -> dict:
        with lock:
            if to < online.clock:
                raise HTTPException(409, "the clock only moves forward")
            release(to)
            online.clock = to
            return {"clock": online.clock, "pending": len(pending)}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        with lock:
            return (
                "# TYPE ledger_reads_total counter\n"
                f"ledger_reads_total {counters['reads']}\n"
                "# TYPE ledger_scores_total counter\n"
                f"ledger_scores_total {counters['scores']}\n"
                "# TYPE ledger_events_ingested_total counter\n"
                f"ledger_events_ingested_total {online.ingested}\n"
                "# TYPE ledger_pending_events gauge\n"
                f"ledger_pending_events {len(pending)}\n"
            )

    return app
