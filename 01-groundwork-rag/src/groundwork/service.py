"""Wires settings into a ready-to-use pipeline. Used by the CLI, the API and the MCP server."""

from __future__ import annotations

import logging

from .config import Settings
from .index import DocIndex, corpus_fingerprint
from .llm import GeminiClient, GeminiEmbedder
from .rag import ExtractiveGenerator, GeminiGenerator, RagPipeline
from .tracing import Tracer

log = logging.getLogger(__name__)


def make_embedder(settings: Settings) -> GeminiEmbedder | None:
    if not settings.embed_model:
        return None
    if not settings.gemini_api_key:
        log.warning("GROUNDWORK_EMBED_MODEL is set but GEMINI_API_KEY is not; using BM25 only")
        return None
    return GeminiEmbedder(settings.gemini_api_key, settings.embed_model, timeout_s=settings.request_timeout_s)


def build_index(settings: Settings) -> DocIndex:
    index = DocIndex.build(
        settings.docs_dir,
        chunk_words=settings.chunk_words,
        chunk_overlap=settings.chunk_overlap,
        embedder=make_embedder(settings),
    )
    index.save(settings.index_path)
    return index


def load_or_build_index(settings: Settings) -> DocIndex:
    """Load the saved index, rebuilding it when documents or the embedding model changed."""
    if settings.index_path.is_file():
        try:
            index = DocIndex.load(settings.index_path)
            fresh = index.fingerprint == corpus_fingerprint(settings.docs_dir)
            same_embedder = index.embed_model == (settings.embed_model if settings.gemini_api_key else None)
            if fresh and same_embedder:
                return index
            log.info("Index is out of date; rebuilding")
        except (ValueError, KeyError, OSError) as exc:
            log.warning("Could not load index (%s); rebuilding", exc)
    return build_index(settings)


def build_pipeline(settings: Settings, index: DocIndex | None = None, offline: bool = False) -> RagPipeline:
    index = index or load_or_build_index(settings)
    if settings.online and not offline:
        client = GeminiClient(
            settings.gemini_api_key or "", settings.gemini_models, timeout_s=settings.request_timeout_s
        )
        generator = GeminiGenerator(client)
    else:
        generator = ExtractiveGenerator(index)
    return RagPipeline(
        index,
        generator,
        embedder=None if offline else make_embedder(settings),
        top_k=settings.top_k,
        min_coverage=settings.min_coverage,
        tracer=Tracer(settings.traces_path),
    )
