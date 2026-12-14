import json
from datetime import date
from decimal import Decimal

from conftest import CORPUS, pdf

from clerk.checks import check, check_all
from clerk.extract import Invoice, parse_text, read

TRUTH = {d["file"]: d for d in json.loads((CORPUS / "truth.json").read_text(encoding="utf-8"))}


def first(kind: str, clean: bool = True) -> dict:
    return next(d for d in TRUTH.values() if d["kind"] == kind and (not d["problems"]) == clean)


def test_each_layout_reads_exactly():
    for kind in ("kz_schet_ru", "kz_shot_kk", "en_invoice", "ru_invoice", "receipt", "held_out_bill"):
        d = first(kind)
        inv = read(pdf(d["file"]), d["file"])
        assert inv.total == Decimal(d["total"]), kind
        assert inv.vat == Decimal(d["vat"]), kind
        assert inv.date == date.fromisoformat(d["date"]), kind
        assert inv.number == d["number"], kind
        assert inv.currency == d["currency"], kind
        assert [str(ln.amount) for ln in inv.lines] == [x["amount"] for x in d["lines"]], kind
        assert check(inv).status == "ok", kind


def test_scan_goes_to_review():
    d = next(d for d in TRUTH.values() if "no_text" in d["problems"])
    r = check(read(pdf(d["file"]), d["file"]))
    assert r.status == "review" and r.flags == ["no_text"]


def test_not_a_pdf_is_a_scan_not_a_crash():
    assert not read(b"hello", "x.pdf").has_text


def test_planted_problems_are_named():
    for problem in ("total_mismatch", "vat_mismatch", "lines_mismatch", "bad_tax_id", "due_before_issue"):
        d = next(d for d in TRUTH.values() if problem in d["problems"])
        r = check(read(pdf(d["file"]), d["file"]))
        assert problem in r.flags, (problem, r.flags)
        assert r.status == "review"


def test_duplicate_inside_a_batch():
    dup = next(d for d in TRUTH.values() if "duplicate" in d["problems"])
    orig = dup["duplicate_of"]
    rs = check_all([read(pdf(orig), orig), read(pdf(dup["file"]), dup["file"])])
    assert "duplicate" not in rs[0].flags and "duplicate" in rs[1].flags


def test_same_invoice_rescanned_under_another_name_is_a_duplicate():
    text = "ТОО «А» БИН 123456789013\nСчет на оплату № 5 от 01.12.2026\nВсего к оплате: 1 000,00\nБез НДС\n"
    a, b = Invoice("a.pdf", "1"), Invoice("b.pdf", "2")
    parse_text(text, a)
    parse_text(text, b)
    assert "duplicate" in check_all([a, b])[1].flags


def test_vat_on_top_math():
    inv = Invoice("x", "x")
    parse_text(
        "Acme Ltd\nInvoice No: 7\nDate: 2026-12-01\nItem  Qty  Price  Amount\n"
        "Thing   2   50.00   100.00\nSubtotal   100.00\nVAT (20%)   20.00\nTotal   120.00 USD\n",
        inv,
    )
    assert (inv.subtotal, inv.vat, inv.total, inv.vat_included) == (Decimal(100), Decimal(20), Decimal(120), False)
    assert check(inv).status == "ok"
    inv.vat = Decimal(25)
    assert "vat_mismatch" in check(inv).flags


def test_vat_included_math():
    inv = Invoice("x", "x")
    parse_text(
        "ТОО «Б» БИН 123456789013\nСчет на оплату № 9 от 01.12.2026\n№  Наименование  Кол-во  Цена  Сумма\n"
        "1   Услуга    1    11 600,00    11 600,00\nИтого:    11 600,00\nВ том числе НДС 16%:    1 600,00\n"
        "Всего к оплате:    11 600,00\n",
        inv,
    )
    assert inv.vat_included and inv.vat == Decimal(1600) and inv.vat_rate == Decimal(16)
    assert check(inv).status == "ok"


def test_missing_fields_go_to_review():
    inv = Invoice("x", "x")
    parse_text("Some letter with no invoice in it at all, just words and more words.\n", inv)
    r = check(inv)
    assert r.status == "review" and "total" in r.missing
