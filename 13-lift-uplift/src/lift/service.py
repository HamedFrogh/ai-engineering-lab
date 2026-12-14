"""HTTP API: should this customer get the coupon?

The model is trained on a randomised pilot (or loaded from artifacts/model.pkl). Each decision returns the
estimated buy probability with and without the coupon, the expected extra profit, and a plain-language segment.
"""

from __future__ import annotations

import pickle
import threading
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .evaluate import profit_if_treated
from .learners import LEARNERS, Uplift, fit
from .simulate import DISCOUNT, FEATURES, MARGIN, SEND_COST, experiment

MODEL_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "model.pkl"
REPORT_PATH = MODEL_PATH.parent / "report.json"


class Customer(BaseModel):
    tenure_months: float = Field(ge=0)
    orders_12m: float = Field(ge=0)
    days_since_last: float = Field(ge=0)
    avg_basket: float = Field(gt=0)
    email_open_rate: float = Field(ge=0, le=1)
    discount_share: float = Field(ge=0, le=1)
    app_user: int = Field(ge=0, le=1)
    support_contacts_90d: float = Field(ge=0)
    region: int = Field(ge=0, le=3)


class Batch(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=10_000)


def default_learner() -> str:
    if REPORT_PATH.exists():
        import json

        return json.loads(REPORT_PATH.read_text())["chosen"]
    return "x_learner"


def train(name: str | None = None, n: int = 40_000, seed: int = 13) -> Uplift:
    name = name or default_learner()
    d = experiment(n, np.random.default_rng(seed))
    return fit(name, d["c"].x, d["t"], d["y"], d["e"], seed=seed)


def segment(uplift: float, p0: float, gain: float) -> str:
    if uplift < -0.05:
        return "sleeping dog: the coupon makes them less likely to buy"
    if gain > 0:
        return "persuadable: the coupon pays for itself"
    if p0 >= 0.5:
        return "sure thing: likely to buy anyway"
    return "lost cause or not worth the discount"


def create_app(model: Uplift | None = None) -> FastAPI:
    if model is None:
        model = pickle.loads(MODEL_PATH.read_bytes()) if MODEL_PATH.exists() else train()
    if model.name == "response" or model.name not in LEARNERS:
        raise ValueError("the service needs an uplift learner, not the response model")
    counters = {"decisions": 0, "coupons": 0}
    lock = threading.Lock()
    app = FastAPI(title="Lift", version="0.1.0")

    def decide(rows: list[Customer]) -> list[dict]:
        x = np.array([[getattr(c, f) for f in FEATURES] for c in rows], dtype=float)
        tau, p0, p1 = model.predict(x)
        gain = profit_if_treated(p0, p1, x[:, FEATURES.index("avg_basket")])
        out = []
        for i in range(len(rows)):
            send = bool(gain[i] > 0)
            out.append(
                {
                    "uplift": round(float(tau[i]), 4),
                    "p_buy_without": round(float(p0[i]), 4),
                    "p_buy_with": round(float(p1[i]), 4),
                    "expected_extra_profit": round(float(gain[i]), 3),
                    "send_coupon": send,
                    "segment": segment(float(tau[i]), float(p0[i]), float(gain[i])),
                }
            )
        with lock:
            counters["decisions"] += len(out)
            counters["coupons"] += sum(o["send_coupon"] for o in out)
        return out

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True, "learner": model.name}

    @app.post("/v1/decide")
    def decide_one(c: Customer) -> dict:
        return decide([c])[0]

    @app.post("/v1/decide/batch")
    def decide_batch(b: Batch) -> dict:
        out = decide(b.customers)
        return {"decisions": out, "coupons": sum(o["send_coupon"] for o in out)}

    @app.get("/v1/policy")
    def policy() -> dict:
        body = {
            "learner": model.name,
            "rule": "send the coupon when p_buy_with * basket * (margin - discount) - send_cost "
            "> p_buy_without * basket * margin",
            "margin": MARGIN,
            "discount": DISCOUNT,
            "send_cost": SEND_COST,
        }
        if REPORT_PATH.exists():
            import json

            r = json.loads(REPORT_PATH.read_text())
            body["rollout"] = {
                k: {"sent_share": v["sent_share"], "profit_per_customer": v["profit_per_customer"]}
                for k, v in r["rollout"]["policies"].items()
            }
        return body

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        with lock:
            return (
                "# TYPE lift_decisions_total counter\n"
                f"lift_decisions_total {counters['decisions']}\n"
                "# TYPE lift_coupons_total counter\n"
                f"lift_coupons_total {counters['coupons']}\n"
            )

    return app
