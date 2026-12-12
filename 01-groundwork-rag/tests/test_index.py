from pathlib import Path

import pytest

from groundwork.index import DocIndex, corpus_fingerprint


class KeywordEmbedder:
    """Deterministic fake: one dimension per keyword."""

    model = "fake-embed"
    vocab = ("install", "invoice", "coffee")

    def embed(self, texts, task="RETRIEVAL_DOCUMENT"):
        return [[float(word in t.lower()) for word in self.vocab] for t in texts]


def test_build_save_load_round_trip(docs_dir: Path, tmp_path: Path):
    index = DocIndex.build(docs_dir)
    path = tmp_path / "idx" / "index.json"
    index.save(path)
    loaded = DocIndex.load(path)
    assert loaded.doc_ids == ["guide.md", "notes.txt"]
    assert loaded.fingerprint == index.fingerprint
    assert [h.chunk.chunk_id for h in loaded.search("invoices")] == [
        h.chunk.chunk_id for h in index.search("invoices")
    ]


def test_fingerprint_changes_when_a_document_changes(docs_dir: Path):
    before = corpus_fingerprint(docs_dir)
    (docs_dir / "notes.txt").write_text("changed", encoding="utf-8")
    assert corpus_fingerprint(docs_dir) != before


def test_search_returns_best_chunk_with_location(docs_dir: Path):
    hits = DocIndex.build(docs_dir).search("When are invoices sent?", k=2)
    assert hits[0].chunk.heading == "Guide > Billing"
    assert hits[0].chunk.location() == "guide.md > Guide > Billing"


def test_hybrid_search_uses_dense_vectors(docs_dir: Path):
    index = DocIndex.build(docs_dir, embedder=KeywordEmbedder())
    assert index.vectors is not None and index.embed_model == "fake-embed"
    # "espresso" matches nothing lexically, but the fake embedding maps "coffee" docs close.
    hits = index.search("coffee espresso", k=1, embedder=KeywordEmbedder())
    assert hits[0].chunk.doc_id == "notes.txt"
    assert hits[0].dense_score is not None


def test_coverage_separates_covered_and_uncovered_questions(sample_index):
    q1 = "How long does approved production access last?"
    q2 = "What is the capital of Australia?"
    assert sample_index.coverage(q1, sample_index.search(q1)) > 0.9
    assert sample_index.coverage(q2, sample_index.search(q2)) < 0.2


def test_empty_folder_and_bad_k(tmp_path: Path, docs_dir: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        DocIndex.build(empty)
    with pytest.raises(ValueError):
        DocIndex.build(docs_dir).search("x", k=0)


def test_old_index_format_is_rejected(tmp_path: Path):
    path = tmp_path / "index.json"
    path.write_text('{"version": 0}', encoding="utf-8")
    with pytest.raises(ValueError):
        DocIndex.load(path)
