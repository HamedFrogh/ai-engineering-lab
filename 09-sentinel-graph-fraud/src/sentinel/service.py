"""A scoring API for the fraud team: review queue, account explanations, and live scoring of new accounts."""

from __future__ import annotations

import threading

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .scorer import Scorer
from .simulate import FEATURES


class Transfer(BaseModel):
    counterparty: int = Field(ge=0)
    amount: float = Field(gt=0)
    direction: str = Field("out", pattern="^(in|out)$")


class NewAccount(BaseModel):
    features: dict[str, float] = Field(default_factory=dict)
    devices: list[int] = Field(default_factory=list, description="existing device ids this account logged in from")
    new_devices: int = Field(1, ge=0, le=5)
    transfers: list[Transfer] = Field(default_factory=list, max_length=200)


def create_app(scorer: Scorer | None = None) -> FastAPI:
    sc = scorer or Scorer()
    lock = threading.Lock()
    app = FastAPI(title="Sentinel", version="0.1.0")

    @app.get("/healthz")
    def healthz():
        return {
            "status": "ok",
            "accounts": sc.split.world.n,
            "threshold": sc.threshold,
            "model_test_pr_auc": sc.meta["test_pr_auc"],
        }

    @app.get("/v1/queue")
    def queue(limit: int = 20):
        return {"queue": sc.queue(min(max(limit, 1), 200))}

    @app.get("/v1/accounts/{account}")
    def account(account: int):
        if not 0 <= account < sc.split.world.n:
            raise HTTPException(404, "no such account")
        return sc.explain(account)

    @app.post("/v1/accounts")
    def add(req: NewAccount):
        unknown = set(req.features) - set(FEATURES)
        if unknown:
            raise HTTPException(422, f"unknown features: {sorted(unknown)}")
        n = sc.split.world.n
        max_dev = int(sc.split.world.device_edges[:, 1].max())
        if any(not 0 <= d <= max_dev for d in req.devices):
            raise HTTPException(422, "unknown device id")
        if any(t.counterparty >= n for t in req.transfers):
            raise HTTPException(422, "unknown counterparty")
        tx = [
            {
                "from": n if t.direction == "out" else t.counterparty,
                "to": t.counterparty if t.direction == "out" else n,
                "amount": t.amount,
            }
            for t in req.transfers
        ]
        with lock:
            return sc.add_account(req.features, req.devices, req.new_devices, tx)

    return app
