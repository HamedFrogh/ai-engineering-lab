"""Uploads: images go to models that can see; documents are turned into text and added to the message."""

from __future__ import annotations

import io
from dataclasses import dataclass

IMAGE_MAGIC = {
    b"\x89PNG\r\n\x1a\n": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"GIF87a": "image/gif",
    b"GIF89a": "image/gif",
}
TEXT_EXTENSIONS = {
    "txt", "md", "markdown", "csv", "tsv", "json", "jsonl", "yaml", "yml", "xml", "html", "htm", "css", "log",
    "py", "js", "ts", "tsx", "jsx", "java", "kt", "c", "h", "cpp", "hpp", "cs", "go", "rs", "rb", "php", "swift",
    "sql", "sh", "toml", "ini", "cfg", "tex", "r", "m", "scala", "dart", "lua", "vue", "svelte",
}  # fmt: skip
MAX_PDF_PAGES = 60


class UploadError(Exception):
    pass


@dataclass
class Parsed:
    kind: str  # image | text
    mime: str
    data: bytes | None
    text: str | None
    truncated: bool = False


def sniff_image(data: bytes) -> str | None:
    for magic, mime in IMAGE_MAGIC.items():
        if data.startswith(magic):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise UploadError("This PDF is password-protected.")
        pages = []
        for i, page in enumerate(reader.pages[:MAX_PDF_PAGES], start=1):
            pages.append(f"[page {i}]\n{(page.extract_text() or '').strip()}")
        return "\n\n".join(pages)
    except UploadError:
        raise
    except Exception as e:  # pypdf raises many kinds of errors on broken files
        raise UploadError("This PDF couldn't be read.") from e


def parse(name: str, data: bytes, max_bytes: int, max_chars: int) -> Parsed:
    if not data:
        raise UploadError("The file is empty.")
    if len(data) > max_bytes:
        raise UploadError(f"Files can be up to {max_bytes // (1024 * 1024)} MB.")
    image = sniff_image(data)
    if image:
        return Parsed("image", image, data, None)
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if data.startswith(b"%PDF"):
        text = _pdf_text(data)
        if not text.replace("[page", "").strip(" \n]0123456789"):
            raise UploadError("This PDF has no text layer (it may be a scan). Try a photo of the page instead.")
    elif ext in TEXT_EXTENSIONS:
        if b"\x00" in data[:4096]:
            raise UploadError("This doesn't look like a text file.")
        text = data.decode("utf-8", errors="replace")
    else:
        raise UploadError("Images (PNG, JPEG, WebP, GIF), PDFs and text or code files can be attached.")
    truncated = len(text) > max_chars
    return Parsed("text", "text/plain", None, text[:max_chars], truncated)
