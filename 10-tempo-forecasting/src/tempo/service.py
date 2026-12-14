"""HTTP API: daily forecasts with calibrated ranges, and how many to order."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .forecaster import Forecaster

MODEL_PATH = Path(os.environ.get("TEMPO_MODEL", Path(__file__).resolve().parents[2] / "artifacts" / "forecaster.pkl"))


class OrderIn(BaseModel):
    store: int
    product: int
    days: int = Field(7, ge=1, le=28)
    on_hand: float = Field(0, ge=0)
    price: float | None = Field(None, gt=0)
    unit_cost: float | None = Field(None, gt=0)


def create_app(fc: Forecaster | None = None) -> FastAPI:
    app = FastAPI(title="Tempo", version="0.1.0")
    state = {"fc": fc, "forecasts": 0, "orders": 0}

    def get() -> Forecaster:
        if state["fc"] is None:
            if not MODEL_PATH.exists():
                raise HTTPException(503, "no trained model yet: run `tempo train`")
            state["fc"] = Forecaster.load(MODEL_PATH)
        return state["fc"]

    def sid(f: Forecaster, store: int, product: int) -> int:
        try:
            return f.series_id(store, product)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e

    @app.get("/healthz")
    def healthz():
        f = get()
        return {"ok": True, "series": f.p.n, "origin_day": f.origin}

    @app.get("/v1/forecast/{store}/{product}")
    def forecast(store: int, product: int, horizon: int = 28, level: int = 80):
        if not 1 <= horizon <= 28 or level not in (80, 95):
            raise HTTPException(422, "horizon must be 1-28 and level 80 or 95")
        f = get()
        out = f.forecast(sid(f, store, product), horizon, level)
        state["forecasts"] += 1
        return {
            "store": store,
            "product": product,
            "level": level,
            "days": [
                {
                    "day_ahead": h + 1,
                    "median": round(float(out["median"][h]), 2),
                    "low": round(float(out["lo"][h]), 2),
                    "high": round(float(out["hi"][h]), 2),
                }
                for h in range(horizon)
            ],
        }

    @app.post("/v1/order")
    def order(req: OrderIn):
        f = get()
        try:
            out = f.order(sid(f, req.store, req.product), req.days, req.on_hand, req.price, req.unit_cost)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        state["orders"] += 1
        return {k: round(v, 3) for k, v in out.items()}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        return f"tempo_forecasts_total {state['forecasts']}\ntempo_orders_total {state['orders']}\n"

    return app


app = create_app()
