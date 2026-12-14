"""Builds the benchmark corpus: invoices and receipts as real PDFs, in five layouts the parser was developed
on and one layout held out (written before tuning and never used to change the parser).

About a third of the documents carry a planted problem a bookkeeper would want caught: totals that don't add
up, wrong VAT, a mistyped BIN, a duplicate, a due date before the issue date. Some are scans with no text layer.
Needs the dev extras (reportlab, pillow) and a DejaVu font for Cyrillic; the generated corpus is committed, so
running the benchmark does not.
"""

from __future__ import annotations

import io
import json
import os
import random
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from .bin import make as make_bin

ROOT = Path(__file__).resolve().parents[2] / "corpus"
FONT_PATHS = [
    os.environ.get("CLERK_FONT", ""),
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/DejaVuSans.ttf",
]

VENDORS_KZ = [
    "ТОО «Алатау Снаб»",
    "ТОО «Kazakh Office Supply»",
    "ИП Сериков А.Б.",
    "ТОО «Шымкент Курылыс»",
    "АО «Астана Логистик»",
    "ТОО «Дала Принт»",
    "ИП Жумабаева Г.К.",
    "ТОО «Steppe IT Solutions»",
]
VENDORS_EN = [
    "Northwind Traders Ltd",
    "Blue Harbor Consulting LLC",
    "Summit Print Co.",
    "Orbit Cloud Services Inc.",
    "Greenfield Catering",
    "Atlas Freight GmbH",
    "Pixel & Code Studio",
    "Meridian Office Supplies",
]
VENDORS_RU = ["ООО «Вектор»", "ООО «СеверСтрой»", "АО «Техносфера»", "ООО «Медиа Плюс»", "ИП Кузнецов И.П."]
BUYERS = ["ТОО «Ромашка KZ»", "ИП Фрог Х.", "Acme Kazakhstan LLP", "ТОО «Береке Трейд»"]
ITEMS_RU = [
    ("Бумага A4, пачка", 2800),
    ("Картридж HP 85A", 24500),
    ("Монтаж сетевого оборудования", 85000),
    ("Услуги доставки", 12000),
    ("Канцелярский набор", 4500),
    ("Аренда проектора, сутки", 15000),
    ("Консультационные услуги, час", 25000),
    ("Ноутбук Lenovo IdeaPad 3", 289000),
    ("Мышь беспроводная", 6900),
    ("Техническое обслуживание кондиционера", 18000),
    ("Печать баннера 3x2 м", 21000),
]
ITEMS_KK = [
    ("A4 қағазы, бума", 2800),
    ("HP 85A картриджі", 24500),
    ("Желілік жабдықты орнату", 85000),
    ("Жеткізу қызметі", 12000),
    ("Кеңсе жиынтығы", 4500),
    ("Проектор жалдау, тәулік", 15000),
    ("Кеңес беру қызметі, сағат", 25000),
    ("Lenovo IdeaPad 3 ноутбугы", 289000),
]
ITEMS_EN = [
    ("Website maintenance, monthly", 450),
    ("Cloud hosting (December)", 129.99),
    ("Logo design", 800),
    ("Consulting, hour", 95),
    ("Business cards x500", 65.5),
    ("Catering for 20 people", 640),
    ("Freight Almaty - Astana", 1250),
    ("Office chairs", 189),
    ("Translation EN-RU, page", 18.75),
    ("SSD 1TB", 89.9),
    ("Printer paper A4 box", 42),
]
MONTHS_RU = [
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
]
MONTHS_KK = [
    "қаңтар",
    "ақпан",
    "наурыз",
    "сәуір",
    "мамыр",
    "маусым",
    "шілде",
    "тамыз",
    "қыркүйек",
    "қазан",
    "қараша",
    "желтоқсан",
]
MONTHS_EN = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
Q = Decimal("0.01")
PLAN = [
    ("kz_schet_ru", 30),
    ("kz_shot_kk", 25),
    ("en_invoice", 30),
    ("ru_invoice", 20),
    ("receipt", 20),
    ("held_out_bill", 25),
]
PROBLEMS = ["total_mismatch", "vat_mismatch", "lines_mismatch", "bad_tax_id", "due_before_issue"]


def money(v: Decimal, style: str) -> str:
    s = f"{v:,.2f}"
    if style == "space":  # 1 234 567,89
        return s.replace(",", " ").replace(".", ",")
    if style == "eu":  # 1.234.567,89
        return s.replace(",", "X").replace(".", ",").replace("X", ".")
    return s


def bin_number(rng: random.Random) -> str:
    while True:
        b = make_bin(f"{rng.randrange(10**10, 10**11):011d}")
        if b:
            return b


def broken_bin(rng: random.Random) -> str:
    b = bin_number(rng)
    return b[:11] + str((int(b[11]) + rng.randint(1, 9)) % 10)


def document(kind: str, i: int, rng: random.Random) -> dict:
    lang = {"kz_schet_ru": "ru", "kz_shot_kk": "kk", "ru_invoice": "ru", "receipt": rng.choice(["ru", "en"])}.get(
        kind, "en"
    )
    issued = date(2026, 1, 1) + timedelta(days=rng.randrange(0, 340))
    due = issued + timedelta(days=rng.choice([7, 10, 14, 30]))
    if kind in ("kz_schet_ru", "kz_shot_kk"):
        currency, vat_rate, included, id_kind = "KZT", rng.choice([16, 16, 16, 0]), True, "BIN"
        items = ITEMS_KK if lang == "kk" else ITEMS_RU
        vendor, scale = rng.choice(VENDORS_KZ), 1
    elif kind == "ru_invoice":
        currency, vat_rate, included, id_kind = "RUB", rng.choice([20, 20, 0]), False, "INN"
        items, vendor, scale = ITEMS_RU, rng.choice(VENDORS_RU), 0.35
    elif kind == "receipt":
        currency = "KZT" if lang == "ru" else rng.choice(["USD", "EUR"])
        vat_rate, included, id_kind = (
            (16 if lang == "ru" else rng.choice([0, 20])),
            True,
            "BIN" if lang == "ru" else None,
        )
        items = ITEMS_RU if lang == "ru" else ITEMS_EN
        vendor, scale = (rng.choice(VENDORS_KZ) if lang == "ru" else rng.choice(VENDORS_EN)), 1
        due = None
    else:
        currency = rng.choice(["USD", "EUR", "KZT"])
        vat_rate, included, id_kind = rng.choice([0, 16, 20, 12]), False, "BIN" if currency == "KZT" else "VAT"
        items, vendor = ITEMS_EN, rng.choice(VENDORS_EN)
        scale = 480 if currency == "KZT" else 1
    n = rng.randint(1, 6)
    lines = []
    for desc, price in rng.sample(items, n):
        qty = Decimal(rng.choice([1, 1, 1, 2, 3, 5, 10, 12]))
        unit = (Decimal(str(price)) * Decimal(str(scale)) * Decimal(str(rng.uniform(0.8, 1.2)))).quantize(Q)
        if currency in ("KZT", "RUB"):
            unit = unit.quantize(Decimal("1"))
        lines.append({"description": desc, "qty": qty, "unit_price": unit, "amount": (qty * unit).quantize(Q)})
    lines_sum = sum((x["amount"] for x in lines), Decimal(0))
    rate = Decimal(vat_rate)
    if included:
        total = lines_sum
        vat = (total * rate / (100 + rate)).quantize(Q, ROUND_HALF_UP)
        subtotal = total
    else:
        subtotal = lines_sum
        vat = (subtotal * rate / 100).quantize(Q, ROUND_HALF_UP)
        total = subtotal + vat
    vendor_id = None
    if id_kind == "BIN":
        vendor_id = bin_number(rng)
    elif id_kind == "INN":
        vendor_id = f"77{rng.randrange(10**7, 10**8)}"
    elif id_kind == "VAT":
        vendor_id = rng.choice(["DE", "GB", "NL"]) + f"{rng.randrange(10**8, 10**9)}"
    number = {
        "en_invoice": f"INV-{2026}-{rng.randrange(100, 9999):04d}",
        "held_out_bill": f"{rng.randrange(1000, 99999)}",
        "receipt": f"{rng.randrange(100000, 999999)}",
    }.get(kind, str(rng.randrange(1, 900)))
    doc = {
        "file": f"{i:03d}-{kind}.pdf",
        "kind": kind,
        "lang": lang,
        "vendor": vendor,
        "vendor_id": vendor_id,
        "id_kind": id_kind,
        "buyer": rng.choice(BUYERS),
        "number": number,
        "date": issued,
        "due_date": due,
        "currency": currency,
        "vat_rate": vat_rate,
        "vat_included": included,
        "subtotal": subtotal,
        "vat": vat,
        "total": total,
        "lines": lines,
        "problems": [],
    }
    # plant a problem in about a third of the documents (the printed numbers are then inconsistent)
    if rng.random() < 0.33:
        options = [
            p
            for p in PROBLEMS
            if (p != "bad_tax_id" or id_kind == "BIN")
            and (p != "due_before_issue" or due)
            and (p != "vat_mismatch" or vat_rate)
            and (p != "lines_mismatch" or not included)
        ]
        p = rng.choice(options)
        doc["problems"].append(p)
        if p == "total_mismatch":
            doc["total"] = total + Decimal(rng.choice([1, 10, 100, 1000]))
        elif p == "vat_mismatch":
            doc["vat"] = (vat * Decimal("1.25")).quantize(Q)
            if not included:
                doc["total"] = subtotal + doc["vat"]
        elif p == "lines_mismatch":
            doc["subtotal"] = subtotal + Decimal(rng.choice([5, 50, 500]))
            doc["vat"] = (doc["subtotal"] * rate / 100).quantize(Q, ROUND_HALF_UP)
            doc["total"] = doc["subtotal"] + doc["vat"]
        elif p == "bad_tax_id":
            doc["vendor_id"] = broken_bin(rng)
        elif p == "due_before_issue":
            doc["due_date"] = issued - timedelta(days=rng.randint(3, 20))
    return doc


# ---------------------------------------------------------------- rendering


def _font():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    for p in FONT_PATHS:
        if p and Path(p).exists():
            pdfmetrics.registerFont(TTFont("DejaVu", p))
            bold = Path(p).with_name("DejaVuSans-Bold.ttf")
            pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(bold) if bold.exists() else p))
            return
    raise SystemExit("A DejaVuSans.ttf font is needed for Cyrillic text; set CLERK_FONT to its path.")


def _date_text(d: date, lang: str, style: str) -> str:
    if style == "iso":
        return d.isoformat()
    if style == "dots":
        return d.strftime("%d.%m.%Y")
    if lang == "ru":
        return f"{d.day} {MONTHS_RU[d.month - 1]} {d.year} г."
    if lang == "kk":
        return f"{d.year} жылғы {d.day} {MONTHS_KK[d.month - 1]}"
    return (
        f"{MONTHS_EN[d.month - 1]} {d.day}, {d.year}"
        if style == "us"
        else f"{d.day} {MONTHS_EN[d.month - 1][:3]} {d.year}"
    )


def _qty(q: Decimal) -> str:
    return str(int(q)) if q == q.to_integral() else str(q)


def render(doc: dict, rng: random.Random) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    width = 80 * 2.835 if doc["kind"] == "receipt" else A4[0]
    height = (180 + 14 * len(doc["lines"])) * 2.835 if doc["kind"] == "receipt" else A4[1]
    c = canvas.Canvas(buf, pagesize=(width, height), invariant=1)
    c.setTitle(doc["number"])
    {
        "kz_schet_ru": _kz_schet,
        "kz_shot_kk": _kz_schet,
        "ru_invoice": _ru_invoice,
        "en_invoice": _en_invoice,
        "receipt": _receipt,
        "held_out_bill": _held_out,
    }[doc["kind"]](c, doc, rng, width, height)
    c.showPage()
    c.save()
    return buf.getvalue()


def _text(c, x, y, s, size=9, bold=False, right=False):
    c.setFont("DejaVu-Bold" if bold else "DejaVu", size)
    (c.drawRightString if right else c.drawString)(x, y, s)


def _kz_schet(c, d, rng, w, h):
    kk = d["lang"] == "kk"
    st = "space"
    y = h - 60
    L = {
        "title": "Төлемге шот" if kk else "Счет на оплату",
        "from": "от" if not kk else "",
        "supplier": "Жеткізуші:" if kk else "Поставщик:",
        "buyer": "Сатып алушы:" if kk else "Покупатель:",
        "bin": "БСН/ЖСН" if kk else "БИН/ИИН",
        "cols": ["№", "Атауы", "Саны", "Бірл.", "Бағасы", "Сомасы"]
        if kk
        else ["№", "Наименование", "Кол-во", "Ед.", "Цена", "Сумма"],
        "total": "Барлығы:" if kk else "Итого:",
        "vat": f"оның ішінде ҚҚС {d['vat_rate']}%:" if kk else f"В том числе НДС {d['vat_rate']}%:",
        "novat": "ҚҚС-сыз" if kk else "Без НДС",
        "pay": "Төлеуге барлығы:" if kk else "Всего к оплате:",
        "due": "Төлеу мерзімі:" if kk else "Оплатить до:",
        "unit": "дана" if kk else "шт",
    }
    _text(c, 40, y, f"{L['supplier']} {L['bin']} {d['vendor_id']}, {d['vendor']}", 9)
    _text(c, 40, y - 14, f"{L['buyer']} {d['buyer']}", 9)
    date_s = _date_text(d["date"], d["lang"], rng.choice(["words", "dots"]))
    title = f"{L['title']} № {d['number']} {L['from']} {date_s}".replace("  ", " ")
    _text(c, 40, y - 50, title, 14, bold=True)
    y -= 85
    xs = [40, 65, 320, 362, 460, 555]
    for j, col in enumerate(L["cols"]):
        _text(c, xs[j], y, col, 9, bold=True, right=j >= 4)
    c.line(40, y - 4, 555, y - 4)
    y -= 18
    for k, ln in enumerate(d["lines"], 1):
        _text(c, xs[0], y, str(k))
        _text(c, xs[1], y, ln["description"])
        _text(c, xs[2], y, _qty(ln["qty"]))
        _text(c, xs[3], y, L["unit"])
        _text(c, xs[4], y, money(ln["unit_price"], st), right=True)
        _text(c, xs[5], y, money(ln["amount"], st), right=True)
        y -= 15
    c.line(40, y + 8, 555, y + 8)
    y -= 10
    _text(c, 450, y, L["total"], 10, bold=True, right=True)
    _text(c, 555, y, money(d["subtotal"], st), 10, right=True)
    y -= 15
    _text(c, 450, y, L["vat"] if d["vat_rate"] else L["novat"], 10, right=True)
    if d["vat_rate"]:
        _text(c, 555, y, money(d["vat"], st), 10, right=True)
    y -= 15
    _text(c, 450, y, L["pay"], 10, bold=True, right=True)
    _text(c, 555, y, money(d["total"], st), 10, bold=True, right=True)
    if d["due_date"]:
        _text(c, 40, y - 40, f"{L['due']} {_date_text(d['due_date'], d['lang'], 'dots')}")
    _text(
        c,
        40,
        y - 80,
        "Руководитель ______________   Бухгалтер ______________"
        if not kk
        else "Басшы ______________   Бухгалтер ______________",
        9,
    )


def _ru_invoice(c, d, rng, w, h):
    y = h - 60
    _text(c, 40, y, d["vendor"], 12, bold=True)
    _text(c, 40, y - 14, f"ИНН {d['vendor_id']}  КПП {rng.randrange(10**8, 10**9)}")
    _text(c, 40, y - 28, "Банк получателя: ПАО «Банк», БИК 044525225")
    _text(
        c,
        40,
        y - 70,
        f"Счёт № {d['number']} от {_date_text(d['date'], 'ru', rng.choice(['words', 'dots']))}",
        14,
        bold=True,
    )
    _text(c, 40, y - 90, f"Покупатель: {d['buyer']}")
    y -= 125
    xs = [40, 65, 340, 420, 555]
    for j, col in enumerate(["№", "Товары (работы, услуги)", "Кол-во", "Цена", "Сумма"]):
        _text(c, xs[j], y, col, 9, bold=True, right=j >= 3)
    y -= 16
    for k, ln in enumerate(d["lines"], 1):
        _text(c, xs[0], y, str(k))
        _text(c, xs[1], y, ln["description"])
        _text(c, xs[2], y, _qty(ln["qty"]))
        _text(c, xs[3], y, money(ln["unit_price"], "space"), right=True)
        _text(c, xs[4], y, money(ln["amount"], "space"), right=True)
        y -= 15
    y -= 10
    rows = [("Итого без НДС:", d["subtotal"])]
    rows.append((f"НДС {d['vat_rate']}%:", d["vat"]) if d["vat_rate"] else ("НДС:", None))
    rows.append(("Всего к оплате:", d["total"]))
    for label, v in rows:
        _text(c, 420, y, label, 10, bold=label.startswith("Всего"), right=True)
        _text(c, 555, y, money(v, "space") if v is not None else "Без НДС", 10, right=True)
        y -= 15
    if d["due_date"]:
        _text(c, 40, y - 20, f"Срок оплаты: до {_date_text(d['due_date'], 'ru', 'dots')}")


def _en_invoice(c, d, rng, w, h):
    st = "eu" if d["currency"] == "EUR" and rng.random() < 0.5 else "comma"
    y = h - 60
    _text(c, 40, y, d["vendor"], 16, bold=True)
    _text(c, 40, y - 16, f"{'BIN' if d['id_kind'] == 'BIN' else 'VAT No.'}: {d['vendor_id']}")
    _text(c, 400, y, "INVOICE", 20, bold=True)
    style = rng.choice(["us", "iso", "short"])
    meta = [("Invoice No:", d["number"]), ("Invoice Date:", _date_text(d["date"], "en", style))]
    if d["due_date"]:
        meta.append(("Due Date:", _date_text(d["due_date"], "en", style)))
    meta.append(("Currency:", d["currency"]))
    for k, (a, b) in enumerate(meta):
        _text(c, 400, y - 30 - 14 * k, a)
        _text(c, 480, y - 30 - 14 * k, b)
    _text(c, 40, y - 60, "Bill To:", bold=True)
    _text(c, 40, y - 74, d["buyer"])
    y -= 130
    xs = [40, 330, 420, 555]
    for j, col in enumerate(["Description", "Qty", "Unit Price", "Amount"]):
        _text(c, xs[j], y, col, 9, bold=True, right=j >= 2)
    y -= 16
    for ln in d["lines"]:
        _text(c, xs[0], y, ln["description"])
        _text(c, xs[1], y, _qty(ln["qty"]))
        _text(c, xs[2], y, money(ln["unit_price"], st), right=True)
        _text(c, xs[3], y, money(ln["amount"], st), right=True)
        y -= 15
    y -= 10
    rows = [("Subtotal", d["subtotal"]), (f"VAT ({d['vat_rate']}%)", d["vat"]), ("Total", d["total"])]
    for label, v in rows:
        _text(c, 430, y, label, 10, bold=label == "Total", right=True)
        _text(c, 555, y, f"{money(v, st)} {d['currency']}" if label == "Total" else money(v, st), 10, right=True)
        y -= 15
    _text(c, 40, y - 30, "Thank you for your business.")


def _receipt(c, d, rng, w, h):
    ru = d["lang"] == "ru"
    y = h - 30
    _text(c, 10, y, d["vendor"], 8, bold=True)
    if d["vendor_id"]:
        _text(c, 10, y - 11, f"БИН {d['vendor_id']}", 7)
    _text(c, 10, y - 24, ("КАССОВЫЙ ЧЕК № " if ru else "RECEIPT # ") + d["number"], 8, bold=True)
    _text(
        c,
        10,
        y - 35,
        _date_text(d["date"], d["lang"], "dots") + f" {rng.randint(9, 21):02d}:{rng.randint(0, 59):02d}",
        7,
    )
    y -= 55
    st = "space" if ru else "comma"
    for ln in d["lines"]:
        _text(c, 10, y, ln["description"], 7)
        y -= 10
        _text(c, 20, y, f"{_qty(ln['qty'])} x {money(ln['unit_price'], st)}", 7)
        _text(c, w - 10, y, money(ln["amount"], st), 7, right=True)
        y -= 12
    y -= 4
    _text(c, 10, y, "ИТОГО:" if ru else "TOTAL", 9, bold=True)
    sym = "" if ru else {"USD": "$", "EUR": "€"}[d["currency"]]
    _text(c, w - 10, y, sym + money(d["total"], st), 9, bold=True, right=True)
    y -= 12
    if d["vat_rate"]:
        _text(c, 10, y, (f"в т.ч. НДС {d['vat_rate']}%" if ru else f"incl. VAT {d['vat_rate']}%"), 7)
        _text(c, w - 10, y, money(d["vat"], st), 7, right=True)
        y -= 12
    _text(c, 10, y, ("Безналичными" if ru else "Card") + f"  {money(d['total'], st)}", 7)
    _text(c, 10, y - 12, ("ФП " if ru else "Ref ") + str(rng.randrange(10**9, 10**10)), 6)


def _held_out(c, d, rng, w, h):
    """A layout with other words and a different column order: never used while building the parser."""
    st = rng.choice(["comma", "space"])
    y = h - 50
    _text(c, 40, y, "TAX INVOICE" if d["vat_rate"] else "BILL", 18, bold=True)
    _text(c, 40, y - 22, f"Invoice # {d['number']}")
    _text(c, 40, y - 36, f"Issued: {_date_text(d['date'], 'en', rng.choice(['short', 'iso']))}")
    if d["due_date"]:
        _text(c, 40, y - 50, f"Payment due: {_date_text(d['due_date'], 'en', rng.choice(['short', 'iso']))}")
    _text(c, 330, y - 22, "Customer", bold=True)
    _text(c, 330, y - 36, d["buyer"])
    y -= 100
    xs = [40, 90, 420, 555]
    for j, col in enumerate(["Qty", "Item", "Rate", "Line total"]):
        _text(c, xs[j], y, col, 9, bold=True, right=j >= 2)
    y -= 16
    for ln in d["lines"]:
        _text(c, xs[0], y, _qty(ln["qty"]))
        _text(c, xs[1], y, ln["description"])
        _text(c, xs[2], y, money(ln["unit_price"], st), right=True)
        _text(c, xs[3], y, money(ln["amount"], st), right=True)
        y -= 15
    y -= 10
    rows = [
        ("Net amount", d["subtotal"]),
        (f"Tax @ {d['vat_rate']}%", d["vat"]),
        (f"Amount due ({d['currency']})", d["total"]),
    ]
    for label, v in rows:
        _text(c, 420, y, label, 10, right=True)
        _text(c, 555, y, money(v, st), 10, right=True)
        y -= 15
    _text(c, 40, 90, f"From: {d['vendor']}", 9, bold=True)
    if d["vendor_id"]:
        _text(c, 40, 76, f"{'BIN' if d['id_kind'] == 'BIN' else 'Tax ID'} {d['vendor_id']}", 9)


def scan(pdf: bytes) -> bytes:
    """A 'scan': the page as a picture, with no text layer."""
    from PIL import Image, ImageDraw, ImageFont
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    img = Image.new("L", (1240, 1754), 255)  # A4 at 150 dpi
    draw = ImageDraw.Draw(img)
    font_path = next(p for p in FONT_PATHS if p and Path(p).exists())
    font = ImageFont.truetype(font_path, 22)
    from pypdf import PdfReader

    text = PdfReader(io.BytesIO(pdf)).pages[0].extract_text() or ""
    for k, line in enumerate(text.splitlines()[:60]):
        draw.text((80, 80 + 30 * k), line, fill=0, font=font)
    out = io.BytesIO()
    c = canvas.Canvas(out, pagesize=A4, invariant=1)
    c.drawImage(ImageReader(img.rotate(0.7, fillcolor=255)), 0, 0, width=A4[0], height=A4[1])
    c.showPage()
    c.save()
    return out.getvalue()


def _json(v):
    if isinstance(v, Decimal):
        return str(v)
    if isinstance(v, date):
        return v.isoformat()
    raise TypeError(type(v))


def build(seed: int = 15) -> list[dict]:
    _font()
    rng = random.Random(seed)
    ROOT.mkdir(exist_ok=True)
    for old in ROOT.glob("*.pdf"):
        old.unlink()
    docs, i = [], 1
    for kind, n in PLAN:
        for _ in range(n):
            d = document(kind, i, rng)
            (ROOT / d["file"]).write_bytes(render(d, rng))
            docs.append(d)
            i += 1
    # duplicates: the same invoice sent twice under another file name
    for src in rng.sample([d for d in docs if not d["problems"] and d["kind"] != "receipt"], 6):
        dup = {
            **src,
            "file": f"{i:03d}-{src['kind']}-resent.pdf",
            "problems": ["duplicate"],
            "duplicate_of": src["file"],
        }
        (ROOT / dup["file"]).write_bytes((ROOT / src["file"]).read_bytes())
        docs.append(dup)
        i += 1
    # scans with no text layer
    for src in rng.sample([d for d in docs if d["kind"] in ("kz_schet_ru", "en_invoice")], 6):
        sc = {**src, "file": f"{i:03d}-scan.pdf", "problems": ["no_text"], "scan_of": src["file"]}
        (ROOT / sc["file"]).write_bytes(scan((ROOT / src["file"]).read_bytes()))
        docs.append(sc)
        i += 1
    (ROOT / "truth.json").write_text(
        json.dumps(docs, default=_json, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return docs
