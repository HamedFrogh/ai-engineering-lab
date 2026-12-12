"""REST API (FastAPI). Interactive docs at /docs once the server runs."""

from __future__ import annotations

import hmac
import logging
import threading

from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .llm import LLMAuthError, LLMError
from .rag import MAX_QUESTION_CHARS, QuestionError, RagPipeline
from .service import build_index, build_pipeline
from .tracing import read_traces, summarize

log = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS, examples=["How do I roll back?"])
    top_k: int | None = Field(None, ge=1, le=20)
    include_sources: bool = True


class CitationOut(BaseModel):
    number: int
    chunk_id: str
    doc_id: str
    location: str
    snippet: str


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    grounded: bool
    citations: list[CitationOut]
    invalid_citations: list[int]
    coverage: float
    model: str | None
    latency_ms: float
    trace_id: str | None
    sources: list[dict] | None = None


def create_app(settings: Settings | None = None, pipeline: RagPipeline | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    state = {"pipeline": pipeline}
    lock = threading.Lock()

    def get_pipeline() -> RagPipeline:
        with lock:
            if state["pipeline"] is None:
                state["pipeline"] = build_pipeline(settings)
            return state["pipeline"]

    app = FastAPI(
        title="Groundwork",
        version=__version__,
        description="Cited answers from your own documents, with refusals when they don't say.",
    )

    @app.get("/health")
    def health() -> dict:
        p = get_pipeline()
        return {
            "status": "ok",
            "version": __version__,
            "documents": len(p.index.doc_ids),
            "chunks": len(p.index.chunks),
            "index_built_at": p.index.built_at,
            "answer_mode": "gemini" if settings.online else "offline-extractive",
            "hybrid_retrieval": p.embedder is not None,
        }

    @app.post("/ask", response_model=AskResponse, response_model_exclude_none=True)
    def ask(body: AskRequest) -> dict:
        try:
            answer = get_pipeline().ask(body.question, top_k=body.top_k)
        except QuestionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except LLMAuthError as exc:
            log.error("Gemini rejected the API key")
            raise HTTPException(status_code=502, detail="The language model rejected the API key") from exc
        except LLMError as exc:
            log.error("LLM failure: %s", exc)
            raise HTTPException(
                status_code=503, detail="The language model is unavailable, try again"
            ) from exc
        data = answer.to_dict(include_sources=body.include_sources)
        if not body.include_sources:
            data.pop("sources", None)
        return data

    @app.get("/search")
    def search(
        q: str = Query(..., min_length=1, max_length=MAX_QUESTION_CHARS), k: int = Query(5, ge=1, le=50)
    ):
        return {"query": q, "hits": [h.to_dict() for h in get_pipeline().search(q, k)]}

    @app.get("/documents")
    def documents() -> dict:
        return {"documents": get_pipeline().index.doc_ids}

    @app.get("/stats")
    def stats(last: int = Query(1000, ge=1, le=100_000)) -> dict:
        return summarize(read_traces(settings.traces_path, last=last))

    @app.post("/reindex")
    def reindex(x_admin_token: str | None = Header(None)) -> dict:
        if not settings.admin_token:
            raise HTTPException(status_code=403, detail="Reindexing over HTTP is disabled")
        if not x_admin_token or not hmac.compare_digest(x_admin_token, settings.admin_token):
            raise HTTPException(status_code=401, detail="Invalid admin token")
        index = build_index(settings)
        with lock:
            state["pipeline"] = build_pipeline(settings, index=index)
        return {"status": "reindexed", "documents": len(index.doc_ids), "chunks": len(index.chunks)}

    return app
