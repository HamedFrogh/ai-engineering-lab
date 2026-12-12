from __future__ import annotations

from pathlib import Path

import pytest

from groundwork.config import Settings
from groundwork.index import DocIndex
from groundwork.rag import ExtractiveGenerator, RagPipeline
from groundwork.tracing import Tracer

PROJECT = Path(__file__).resolve().parents[1]
SAMPLE_DOCS = PROJECT / "data" / "docs"
GOLDEN = PROJECT / "evals" / "golden.jsonl"


@pytest.fixture(scope="session")
def sample_index() -> DocIndex:
    return DocIndex.build(SAMPLE_DOCS)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        docs_dir=SAMPLE_DOCS,
        index_path=tmp_path / "index.json",
        traces_path=tmp_path / "traces.jsonl",
    )


@pytest.fixture
def pipeline(sample_index: DocIndex, tmp_path: Path) -> RagPipeline:
    return RagPipeline(
        sample_index, ExtractiveGenerator(sample_index), tracer=Tracer(tmp_path / "traces.jsonl")
    )


@pytest.fixture
def docs_dir(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    root.mkdir()
    (root / "guide.md").write_text(
        "# Guide\n\n## Setup\n\nRun the installer, then restart.\n\n"
        "## Billing\n\nInvoices are sent monthly.\n",
        encoding="utf-8",
    )
    (root / "notes.txt").write_text("Plain text notes about the coffee machine.", encoding="utf-8")
    return root
