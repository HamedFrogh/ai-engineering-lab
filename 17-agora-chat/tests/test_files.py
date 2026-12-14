import io

import pytest

from agora.files import UploadError, parse

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
MB = 1024 * 1024


def pdf_with_text(text: str) -> bytes:
    """A tiny one-page PDF with a text layer, built by hand so the test needs no PDF writer."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % i + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1))
    for off in offsets:
        out.write(b"%010d 00000 n \n" % off)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref))
    return out.getvalue()


def test_image_is_recognised_by_its_bytes_not_its_name():
    p = parse("holiday.txt", PNG, MB, 1000)
    assert p.kind == "image" and p.mime == "image/png"


def test_text_and_code_files():
    p = parse("main.py", b"print('hi')\n", MB, 1000)
    assert p.kind == "text" and "print" in p.text


def test_long_text_is_cut_and_flagged():
    p = parse("big.md", b"word " * 10_000, MB, 1000)
    assert len(p.text) <= 1100 and p.truncated


def test_pdf_text_is_read():
    p = parse("paper.pdf", pdf_with_text("Hello from a PDF"), MB, 10_000)
    assert p.kind == "text" and "Hello from a PDF" in p.text


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("empty.txt", b"", "empty"),
        ("big.txt", b"x" * (MB + 1), "up to"),
        ("binary.txt", b"\x00\x01\x02\xff" * 50, "text file"),
        ("program.exe", b"MZ....", "can be attached"),
        ("broken.pdf", b"%PDF-1.4 garbage", "PDF"),
    ],
)
def test_bad_files_get_a_clear_reason(name, data, message):
    with pytest.raises(UploadError, match=message):
        parse(name, data, MB, 1000)
