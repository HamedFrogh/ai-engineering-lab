"""HTTP service: the cascade behind FastAPI.

POST /v1/classify  {"texts": ["..."]} -> one decision per text (label, confidence, who answered)
GET  /v1/stats     -> requests, share answered by the student, LLM spend vs sending everything to the LLM
GET  /healthz

With GEMINI_API_KEY set, unsure messages go to Gemini. Without it the service still answers, and marks
those messages ``"source": "unsure"`` so a caller can route them to a person.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .cascade import Cascade
from .pipeline import ARTIFACTS, shipped_threshold
from .student import Student
from .teacher import Cache, GeminiTeacher

MAX_TEXTS = 100
MAX_CHARS = 2000


class ClassifyRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_TEXTS)


def build_cascade(model_dir: Path = ARTIFACTS) -> Cascade:
    student = Student.load(model_dir / "student.npz")
    threshold = float(os.environ.get("APPRENTICE_THRESHOLD", shipped_threshold()))
    key = os.environ.get("GEMINI_API_KEY")
    teacher = None
    if key:
        cache = os.environ.get("APPRENTICE_CACHE")
        teacher = GeminiTeacher(
            api_key=key,
            model=os.environ.get("APPRENTICE_GEMINI_MODEL", "gemini-3.8-flash"),
            cache=Cache(Path(cache) if cache else None),
        )
    return Cascade(student, teacher, threshold)


def create_app(cascade: Cascade | None = None) -> FastAPI:
    app = FastAPI(title="apprentice", version="0.1.0")
    state = {"cascade": cascade}

    def get() -> Cascade:
        if state["cascade"] is None:
            state["cascade"] = build_cascade()
        return state["cascade"]

    @app.get("/healthz")
    def healthz() -> dict:
        c = get()
        return {"ok": True, "threshold": c.threshold, "llm": c.teacher is not None}

    @app.post("/v1/classify")
    def classify(req: ClassifyRequest) -> dict:
        if any(len(t) > MAX_CHARS for t in req.texts):
            raise HTTPException(413, f"each text must be at most {MAX_CHARS} characters")
        try:
            decisions = get().classify(req.texts)
        except Exception as exc:  # the LLM failed: say so rather than return half an answer
            raise HTTPException(502, f"LLM call failed: {type(exc).__name__}") from exc
        return {
            "results": [{"label": d.label, "confidence": round(d.confidence, 4), "source": d.source} for d in decisions]
        }

    @app.get("/v1/stats")
    def stats() -> dict:
        return get().stats.as_dict()

    return app


app = create_app()
