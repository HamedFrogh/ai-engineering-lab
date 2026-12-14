"""HTTP service over the shipped model.

GET  /v1/users/{user_id}/recommendations?k=10    known user: candidates from ALS + co-watch + popular, re-ranked
POST /v1/recommendations {"recent_items": [...]}  new user: fold their watches into ALS, then the same pipeline
GET  /v1/items/{item_id}/similar?k=10             "because you watched": co-watch neighbours
GET  /healthz
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .pipeline import ARTIFACTS
from .rank import Context, Ranker, recommend
from .world import GENRES

MAX_K = 100


class NewUser(BaseModel):
    recent_items: list[int] = Field(min_length=1, max_length=500)
    k: int = Field(10, ge=1, le=MAX_K)


def create_app(model_dir: Path = ARTIFACTS) -> FastAPI:
    app = FastAPI(title="marquee", version="0.1.0")
    state: dict = {}

    def model() -> tuple[Context, Ranker]:
        if not state:
            state["ctx"] = Context.load(model_dir / "model.npz")
            state["ranker"] = Ranker.load(model_dir / "ranker.npz")
        return state["ctx"], state["ranker"]

    def items(ctx: Context, ids: np.ndarray) -> list[dict]:
        return [{"item": int(i), "genre": GENRES[int(ctx.item_genre[i])]} for i in ids]

    @app.get("/healthz")
    def healthz() -> dict:
        ctx, _ = model()
        return {"ok": True, "users": ctx.n_users, "items": ctx.n_items}

    @app.get("/v1/users/{user_id}/recommendations")
    def for_user(user_id: int, k: int = Query(10, ge=1, le=MAX_K), rerank: bool = True) -> dict:
        ctx, ranker = model()
        if not 0 <= user_id < ctx.n_users:
            raise HTTPException(404, "unknown user; POST /v1/recommendations with their recent watches instead")
        recs = recommend(ctx, ranker if rerank else None, ctx.profile(user_id), k)
        return {"user": user_id, "reranked": rerank, "items": items(ctx, recs)}

    @app.post("/v1/recommendations")
    def for_new_user(req: NewUser) -> dict:
        ctx, ranker = model()
        bad = [i for i in req.recent_items if not 0 <= i < ctx.n_items]
        if bad:
            raise HTTPException(422, f"unknown items: {bad[:5]}")
        recs = recommend(ctx, ranker, ctx.profile_from_items(req.recent_items), req.k)
        return {"items": items(ctx, recs)}

    @app.get("/v1/items/{item_id}/similar")
    def similar(item_id: int, k: int = Query(10, ge=1, le=MAX_K)) -> dict:
        ctx, _ = model()
        if not 0 <= item_id < ctx.n_items:
            raise HTTPException(404, "unknown item")
        row = ctx.knn.sim[item_id].toarray().ravel()
        top = np.argsort(-row, kind="stable")[:k]
        return {"item": item_id, "genre": GENRES[int(ctx.item_genre[item_id])], "similar": items(ctx, top)}

    return app


app = create_app()
