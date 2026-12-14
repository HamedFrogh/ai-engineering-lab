import io
import json

import httpx
from conftest import CORPUS, pdf
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from clerk import export, llm
from clerk.pipeline import process
from clerk.service import app

TRUTH = json.loads((CORPUS / "truth.json").read_text(encoding="utf-8"))
SCAN = next(d for d in TRUTH if "no_text" in d["problems"])
CLEAN = [d["file"] for d in TRUTH if not d["problems"]][:3]


def fake_gemini(answer: dict, seen: list):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(answer)}]}}]})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_ai_reads_a_scan_but_it_still_goes_to_review(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    seen = []
    answer = {
        "vendor": "ТОО «Тест»",
        "vendor_id": "123456789013",
        "number": "77",
        "date": "2026-12-01",
        "currency": "kzt",
        "total": "11600.00",
        "vat": 1600,
        "vat_rate": 16,
        "vat_included": True,
        "lines": [{"description": "Услуга", "qty": 1, "unit_price": "11600", "amount": "11600.00"}],
    }
    [r] = process([(SCAN["file"], pdf(SCAN["file"]))], client=fake_gemini(answer, seen))
    inv = r.invoice
    assert inv.source == "ai" and inv.total == 11600 and inv.currency == "KZT" and inv.id_kind == "BIN"
    assert "read_by_ai" in r.flags and r.status == "review"
    assert seen[0]["contents"][0]["parts"][0]["inline_data"]["mime_type"] == "application/pdf"


def test_ai_not_called_when_the_text_reader_is_enough():
    seen = []
    process([(CLEAN[0], pdf(CLEAN[0]))], client=fake_gemini({}, seen))
    assert seen == []


def test_ai_outage_leaves_the_document_in_review():
    def boom(request):
        return httpx.Response(500)

    [r] = process([(SCAN["file"], pdf(SCAN["file"]))], client=httpx.Client(transport=httpx.MockTransport(boom)))
    assert r.status == "review" and r.flags == ["no_text"]


def test_bad_ai_answer_is_ignored_field_by_field():
    inv = llm.apply(
        process([(SCAN["file"], pdf(SCAN["file"]))])[0].invoice,
        {"total": "lots", "date": "yesterday", "lines": ["x", {"amount": None}], "vendor": {"a": 1}},
    )
    assert inv.total is None and inv.date is None and inv.lines == [] and inv.vendor is None


def test_exports():
    results = process([(f, pdf(f)) for f in CLEAN] + [(SCAN["file"], pdf(SCAN["file"]))])
    wb = load_workbook(io.BytesIO(export.render("xlsx", results)))
    assert wb.sheetnames == ["Documents", "Lines", "Review"]
    assert wb["Documents"].max_row == 5 and wb["Review"].max_row == 2
    assert isinstance(wb["Documents"]["N2"].value, int | float)  # totals are numbers, not text
    xero = export.render("xero", results).decode("utf-8-sig").splitlines()
    assert xero[0].startswith("*ContactName") and len(xero) == 1 + sum(len(r.invoice.lines) for r in results[:3])
    qb = export.render("quickbooks", results).decode("utf-8-sig")
    assert qb.startswith("Bill No,Supplier")


def test_service_round_trip(monkeypatch):
    monkeypatch.delenv("CLERK_API_KEY", raising=False)
    c = TestClient(app)
    assert "Clerk" in c.get("/").text
    files = [("files", (f, pdf(f), "application/pdf")) for f in CLEAN]
    j = c.post("/api/extract", files=files).json()
    assert j["summary"] == {"documents": 3, "ok": 3, "review": 0}
    x = c.post("/api/extract?format=xlsx", files=files)
    assert x.status_code == 200 and x.content[:2] == b"PK"
    assert "clerk_documents_total" in c.get("/metrics").text


def test_service_rejects_bad_input(monkeypatch):
    monkeypatch.delenv("CLERK_API_KEY", raising=False)
    c = TestClient(app)
    assert c.post("/api/extract", files=[("files", ("a.pdf", b"not a pdf", "application/pdf"))]).status_code == 415
    assert (
        c.post("/api/extract?format=docx", files=[("files", ("a.pdf", pdf(CLEAN[0]), "application/pdf"))]).status_code
        == 422
    )


def test_service_api_key(monkeypatch):
    monkeypatch.setenv("CLERK_API_KEY", "secret")
    c = TestClient(app)
    files = [("files", (CLEAN[0], pdf(CLEAN[0]), "application/pdf"))]
    assert c.post("/api/extract", files=files).status_code == 401
    assert c.post("/api/extract", files=files, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/api/extract", files=files, headers={"X-API-Key": "secret"}).status_code == 200
    assert c.get("/healthz").json()["api_key_required"] is True
