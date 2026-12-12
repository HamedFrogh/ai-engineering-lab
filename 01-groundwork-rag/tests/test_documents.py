from pathlib import Path

import pytest

from groundwork.documents import (
    Document,
    Section,
    chunk_document,
    html_to_markdownish,
    load_document,
    load_documents,
    split_markdown_sections,
)


def test_sections_keep_heading_path():
    text = "# Title\nintro\n## A\nalpha\n### A1\ndeep\n## B\nbeta\n"
    sections = split_markdown_sections(text)
    assert [s.heading_path for s in sections] == [
        ["Title"],
        ["Title", "A"],
        ["Title", "A", "A1"],
        ["Title", "B"],
    ]
    assert sections[2].text == "deep"


def test_headings_inside_code_blocks_are_ignored():
    text = "# Real\n```bash\n# not a heading\necho hi\n```\n"
    sections = split_markdown_sections(text)
    assert len(sections) == 1
    assert "# not a heading" in sections[0].text


def test_html_is_converted_with_headings_and_without_scripts():
    html = "<html><head><style>x{}</style></head><body><h1>T</h1><p>Hello <b>there</b></p>"
    html += "<script>alert(1)</script><h2>Sub</h2><li>item</li></body></html>"
    text = html_to_markdownish(html)
    assert "# T" in text and "## Sub" in text and "Hello there" in text
    assert "alert" not in text and "x{}" not in text


def test_chunks_respect_size_and_overlap_for_long_paragraphs():
    words = [f"w{i}" for i in range(250)]
    doc = Document("d.md", "D", [Section(["D"], " ".join(words))], sha256="x")
    chunks = chunk_document(doc, chunk_words=100, overlap=20)
    assert all(len(c.text.split()) <= 100 for c in chunks)
    assert chunks[1].text.split()[0] == "w80"  # 20-word overlap with the first window
    assert chunks[-1].text.split()[-1] == "w249"  # nothing lost at the end
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_short_paragraphs_are_packed_without_crossing_sections():
    doc = Document("d.md", "D", [Section(["A"], "one two\n\nthree four"), Section(["B"], "five")], sha256="x")
    chunks = chunk_document(doc, chunk_words=50, overlap=5)
    assert [c.heading for c in chunks] == ["A", "B"]
    assert chunks[0].text == "one two\nthree four"


def test_invalid_overlap_is_rejected():
    doc = Document("d.md", "D", [Section([], "x")], sha256="x")
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_words=10, overlap=10)


def test_load_documents_reads_supported_files_only(docs_dir: Path):
    (docs_dir / "image.png").write_bytes(b"\x89PNG")
    docs = load_documents(docs_dir)
    assert sorted(d.doc_id for d in docs) == ["guide.md", "notes.txt"]
    guide = next(d for d in docs if d.doc_id == "guide.md")
    assert guide.title == "Guide"


def test_pdf_pages_are_tracked(tmp_path: Path):
    pypdf = pytest.importorskip("pypdf")
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    path = tmp_path / "blank.pdf"
    with path.open("wb") as fh:
        writer.write(fh)
    doc = load_document(path, tmp_path)
    assert doc.doc_id == "blank.pdf"
    assert doc.sections == []  # a blank page has no text, and that must not crash


def test_missing_folder_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "nope")
