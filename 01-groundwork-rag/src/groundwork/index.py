"""The searchable index: chunks + BM25 + optional dense vectors, stored as one JSON file."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np

from .bm25 import BM25
from .documents import Chunk, chunk_document, discover_files, load_documents
from .text import query_terms, tokenize

log = logging.getLogger(__name__)

INDEX_VERSION = 1
RRF_K = 60


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str], task: str = ...) -> list[list[float]]: ...


@dataclass
class SearchHit:
    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    dense_score: float | None = None

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "location": self.chunk.location(),
            "score": round(self.score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "dense_score": None if self.dense_score is None else round(self.dense_score, 4),
            "text": self.chunk.text,
        }


def corpus_fingerprint(root: Path) -> str:
    """Hash of every file path and content, so a stale index is detected on startup."""
    digest = hashlib.sha256()
    for path in discover_files(root):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class DocIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        bm25: BM25,
        fingerprint: str = "",
        vectors: np.ndarray | None = None,
        embed_model: str | None = None,
        built_at: str | None = None,
    ) -> None:
        self.chunks = chunks
        self.bm25 = bm25
        self.fingerprint = fingerprint
        self.vectors = vectors
        self.embed_model = embed_model
        self.built_at = built_at or datetime.now(UTC).isoformat(timespec="seconds")

    # ---------- building ----------

    @classmethod
    def build(
        cls,
        docs_dir: Path,
        chunk_words: int = 160,
        chunk_overlap: int = 30,
        embedder: Embedder | None = None,
    ) -> DocIndex:
        docs = load_documents(docs_dir)
        if not docs:
            raise ValueError(f"No supported documents found in {docs_dir}")
        chunks = [c for d in docs for c in chunk_document(d, chunk_words, chunk_overlap)]
        bm25 = BM25().fit([tokenize(f"{c.title} {c.heading} {c.text}") for c in chunks])
        vectors = None
        if embedder is not None:
            raw = embedder.embed([f"{c.heading}\n{c.text}" for c in chunks], task="RETRIEVAL_DOCUMENT")
            vectors = _normalize(np.asarray(raw, dtype=np.float32))
        log.info("Indexed %d chunks from %d documents", len(chunks), len(docs))
        return cls(
            chunks,
            bm25,
            fingerprint=corpus_fingerprint(docs_dir),
            vectors=vectors,
            embed_model=getattr(embedder, "model", None),
        )

    # ---------- persistence ----------

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": INDEX_VERSION,
            "built_at": self.built_at,
            "fingerprint": self.fingerprint,
            "embed_model": self.embed_model,
            "chunks": [c.to_dict() for c in self.chunks],
            "bm25": self.bm25.to_dict(),
            "vectors": None if self.vectors is None else self.vectors.round(6).tolist(),
        }
        # Write to a temp file and rename, so a crash never leaves a half-written index.
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> DocIndex:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != INDEX_VERSION:
            raise ValueError(f"Index format {data.get('version')} is not supported; rebuild it")
        vectors = data.get("vectors")
        return cls(
            chunks=[Chunk.from_dict(c) for c in data["chunks"]],
            bm25=BM25.from_dict(data["bm25"]),
            fingerprint=data.get("fingerprint", ""),
            vectors=None if vectors is None else np.asarray(vectors, dtype=np.float32),
            embed_model=data.get("embed_model"),
            built_at=data.get("built_at"),
        )

    # ---------- querying ----------

    @property
    def doc_ids(self) -> list[str]:
        return sorted({c.doc_id for c in self.chunks})

    def coverage(self, query: str, hits: list[SearchHit]) -> float:
        """IDF-weighted share of query terms that appear in the retrieved chunks (0..1).

        This is the evidence check: if the important words of a question are nowhere in
        what we retrieved, the documents probably do not answer it, so we refuse instead of
        letting the model guess.
        """
        terms = set(query_terms(query))
        if not terms:
            return 0.0
        found: set[str] = set()
        for hit in hits:
            found |= set(tokenize(f"{hit.chunk.title} {hit.chunk.heading} {hit.chunk.text}"))
        total = sum(self.bm25.term_idf(t) for t in terms)
        matched = sum(self.bm25.term_idf(t) for t in terms if t in found)
        return matched / total if total else 0.0

    def search(self, query: str, k: int = 5, embedder: Embedder | None = None) -> list[SearchHit]:
        if k < 1:
            raise ValueError("k must be at least 1")
        pool = max(k * 4, 20)
        lexical = self.bm25.top(tokenize(query), pool)
        bm25_scores = dict(lexical)

        dense: list[tuple[int, float]] = []
        if embedder is not None and self.vectors is not None:
            query_vec = np.asarray(embedder.embed([query], task="RETRIEVAL_QUERY")[0], dtype=np.float32)
            query_vec /= np.linalg.norm(query_vec) or 1.0
            sims = self.vectors @ query_vec
            order = np.argsort(-sims)[:pool]
            dense = [(int(i), float(sims[i])) for i in order]
        dense_scores = dict(dense)

        if not dense:
            ranked = [(idx, score) for idx, score in lexical[:k]]
            return [SearchHit(self.chunks[i], s, bm25_score=s) for i, s in ranked]

        # Reciprocal rank fusion: robust to the two scores living on different scales.
        fused: dict[int, float] = {}
        for ranking in (lexical, dense):
            for rank, (idx, _) in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
        ranked = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [
            SearchHit(
                self.chunks[i],
                score,
                bm25_score=bm25_scores.get(i, 0.0),
                dense_score=dense_scores.get(i),
            )
            for i, score in ranked
        ]
