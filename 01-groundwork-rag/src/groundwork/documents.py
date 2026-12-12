"""Load documents from disk and split them into retrievable chunks.

Chunks keep the heading path they came from ("Deploys > Rollback") and, for PDFs, the page
number, so every answer can point to a precise place in the source.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path

log = logging.getLogger(__name__)

TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".rst"}
HTML_SUFFIXES = {".html", ".htm"}
PDF_SUFFIXES = {".pdf"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | HTML_SUFFIXES | PDF_SUFFIXES
MAX_FILE_BYTES = 20 * 1024 * 1024

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


@dataclass
class Section:
    heading_path: list[str]
    text: str
    page: int | None = None


@dataclass
class Document:
    doc_id: str
    title: str
    sections: list[Section]
    sha256: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    heading: str
    text: str
    page: int | None = None
    meta: dict = field(default_factory=dict)

    def location(self) -> str:
        parts = [self.doc_id]
        if self.heading:
            parts.append(self.heading)
        if self.page is not None:
            parts.append(f"page {self.page}")
        return " > ".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Chunk:
        return cls(**data)


class _HTMLText(HTMLParser):
    _SKIP = frozenset({"script", "style", "noscript", "head"})
    _BLOCK = frozenset({"p", "div", "li", "br", "tr", "section", "article", "pre", "blockquote"})

    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []
        self._buf: list[str] = []
        self._skip = 0
        self._heading: int | None = None

    def _flush(self) -> None:
        text = " ".join("".join(self._buf).split())
        self._buf = []
        if not text:
            return
        if self._heading:
            self.lines.append(f"{'#' * self._heading} {text}")
        else:
            self.lines.append(text)
        self.lines.append("")

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip += 1
        elif re.fullmatch(r"h[1-6]", tag):
            self._flush()
            self._heading = int(tag[1])
        elif tag in self._BLOCK:
            self._flush()

    def handle_endtag(self, tag):
        if tag in self._SKIP:
            self._skip = max(0, self._skip - 1)
        elif re.fullmatch(r"h[1-6]", tag):
            self._flush()
            self._heading = None
        elif tag in self._BLOCK:
            self._flush()

    def handle_data(self, data):
        if not self._skip:
            self._buf.append(data)

    def text(self) -> str:
        self._flush()
        return "\n".join(self.lines)


def html_to_markdownish(html: str) -> str:
    parser = _HTMLText()
    parser.feed(html)
    parser.close()
    return parser.text()


def split_markdown_sections(text: str) -> list[Section]:
    """Split Markdown text on headings, keeping the full heading path for each section."""
    sections: list[Section] = []
    path: list[tuple[int, str]] = []
    buf: list[str] = []
    in_code = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(heading_path=[h for _, h in path], text=body))
        buf.clear()

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, match.group(2).strip()))
        else:
            buf.append(line)
    flush()
    return sections


def _read_pdf(path: Path) -> list[Section]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError("PDF support needs the optional extra: pip install 'groundwork-rag[pdf]'") from exc
    reader = PdfReader(str(path))
    sections = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(Section(heading_path=[], text=text, page=number))
    return sections


def _title_for(path: Path, sections: list[Section]) -> str:
    for section in sections:
        if section.heading_path:
            return section.heading_path[0]
    return path.stem.replace("-", " ").replace("_", " ").title()


def load_document(path: Path, root: Path) -> Document:
    raw = path.read_bytes()
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"{path} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")
    suffix = path.suffix.lower()
    if suffix in PDF_SUFFIXES:
        sections = _read_pdf(path)
    else:
        text = raw.decode("utf-8", errors="replace")
        if suffix in HTML_SUFFIXES:
            text = html_to_markdownish(text)
        sections = split_markdown_sections(text)
    doc_id = path.relative_to(root).as_posix()
    return Document(
        doc_id=doc_id,
        title=_title_for(path, sections),
        sections=sections,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def discover_files(root: Path) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Documents folder not found: {root}")
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not p.name.startswith(".")
    )


def load_documents(root: Path) -> list[Document]:
    docs = []
    for path in discover_files(root):
        try:
            doc = load_document(path, root)
        except Exception as exc:  # one bad file should not stop the whole index
            log.warning("Skipping %s: %s", path, exc)
            continue
        if doc.sections:
            docs.append(doc)
    return docs


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _windows(words: list[str], size: int, overlap: int) -> Iterable[list[str]]:
    step = size - overlap
    for start in range(0, len(words), step):
        yield words[start : start + size]
        if start + size >= len(words):
            break


def chunk_document(doc: Document, chunk_words: int = 160, overlap: int = 30) -> list[Chunk]:
    """Pack paragraphs into chunks of about `chunk_words` words, never crossing a section.

    Paragraphs are kept whole when they fit; a paragraph longer than the limit is cut into
    overlapping windows so no text is lost at the boundary.
    """
    if overlap >= chunk_words:
        raise ValueError("overlap must be smaller than chunk_words")
    chunks: list[Chunk] = []

    def emit(section: Section, text: str) -> None:
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}::{len(chunks)}",
                doc_id=doc.doc_id,
                title=doc.title,
                heading=" > ".join(section.heading_path),
                text=text,
                page=section.page,
            )
        )

    for section in doc.sections:
        current: list[str] = []
        size = 0
        for para in _paragraphs(section.text):
            words = para.split()
            if len(words) > chunk_words:
                if current:
                    emit(section, "\n".join(current))
                    current, size = [], 0
                for window in _windows(words, chunk_words, overlap):
                    emit(section, " ".join(window))
                continue
            if current and size + len(words) > chunk_words:
                emit(section, "\n".join(current))
                current, size = [], 0
            current.append("\n".join(" ".join(line.split()) for line in para.splitlines() if line.strip()))
            size += len(words)
        if current:
            emit(section, "\n".join(current))
    return chunks
