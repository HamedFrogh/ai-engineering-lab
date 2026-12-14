"""Fifteen invoices typed in by hand, in wordings and layouts the generator never makes ("Сумма к оплате",
"Итого с НДС", "Amount payable", "Kč"...). Written in one go before the parser was ever run on them, and the
parser was not changed after seeing its score here. They show how the text reader does on paperwork it was not
built around, and why the review queue and the AI reader exist."""

UNSEEN = [
    {
        "text": """ТОО «Нур Сервис»                         БИН 060740003364
Счет-фактура № СФ-0012
Дата выписки: 03.11.2026
Наименование товара          Кол-во    Цена        Сумма
Обслуживание сайта             1       120 000     120 000
Итого с НДС:                                       120 000
в т.ч. НДС 16%:                                    16 551,72
Сумма к оплате: 120 000 тг.
""",
        "want": {
            "vendor": "ТОО «Нур Сервис»",
            "number": "СФ-0012",
            "date": "2026-11-03",
            "total": "120000",
            "vat": "16551.72",
            "currency": "KZT",
            "lines": 1,
        },
    },
    {
        "text": """Quick Fix Plumbing
123 Main St, Springfield
INVOICE #1047                    Date: 11/02/2026
Service                               Hours    Rate      Amount
Leak repair                           2        85.00     170.00
Parts                                 1        42.50      42.50
                                      Sub Total           212.50
                                      Sales Tax 8%         17.00
                                      Amount payable      229.50
""",
        "want": {
            "vendor": "Quick Fix Plumbing",
            "number": "1047",
            "total": "229.50",
            "vat": "17.00",
            "currency": None,
            "lines": 2,
        },
    },
    {
        "text": """ИП Ахметов Б.Т.    ИИН 850214300127
СЧЕТ НА ОПЛАТУ № 55 от 1 декабря 2026 года
№   Товар                     Кол.   Ед.изм.   Цена      Сумма
1   Мешок цемента М400        40     мешок     2 650     106 000
2   Доставка                  1      усл.      15 000    15 000
Всего наименований 2, на сумму 121 000,00 KZT
Без НДС
""",
        "want": {
            "vendor": "ИП Ахметов Б.Т.",
            "number": "55",
            "date": "2026-12-01",
            "total": "121000",
            "vat": "0",
            "currency": "KZT",
            "lines": 2,
        },
    },
    {
        "text": """Freelance design – Aigerim K.
Invoice no. 2026-031         Issue date: 5 November 2026
Payment terms: 14 days
Item                                   Price
Instagram post set (10)             €300.00
Brand guide PDF                     €450.00
TOTAL DUE                           €750.00
VAT not applicable
""",
        "want": {
            "vendor": "Freelance design – Aigerim K.",
            "number": "2026-031",
            "date": "2026-11-05",
            "total": "750",
            "vat": "0",
            "currency": "EUR",
            "lines": 2,
        },
    },
    {
        "text": """ТОО «Green Market»
Чек продажи № 000981     12.10.2026 18:44
Молоко 3,2% 1л         2 * 690,00 = 1 380,00
Хлеб бородинский       1 * 450,00 =   450,00
Итого:  1 830,00
НДС 16%:  252,41
Оплата картой: 1 830,00
""",
        "want": {
            "vendor": "ТОО «Green Market»",
            "number": "000981",
            "date": "2026-10-12",
            "total": "1830",
            "vat": "252.41",
            "currency": None,
            "lines": 2,
        },
    },
    {
        "text": """Northstar Software s.r.o.        DIČ CZ28123456
Faktura / Invoice 2026-0457
Date: 2026-10-30     Due: 2026-11-13
Description                         Qty     Unit       Total
Annual license                      1       24 000,00  24 000,00
Základ / Net                                           24 000,00
DPH / VAT 21 %                                          5 040,00
Celkem / Total  Kč                                     29 040,00
""",
        "want": {
            "vendor": "Northstar Software s.r.o.",
            "number": "2026-0457",
            "date": "2026-10-30",
            "due_date": "2026-11-13",
            "total": "29040",
            "vat": "5040",
            "lines": 1,
        },
    },
    {
        "text": """Астана Клининг ТОО
Төлем шоты № 12, 2026 ж. 9 қараша
Жұмыс түрі                         Саны     Бағасы     Сомасы
Кеңсені тазалау                    4        25 000     100 000
Жиыны:                                                 100 000
ҚҚС 16%:                                                13 793,10
""",
        "want": {"number": "12", "date": "2026-11-09", "total": "100000", "vat": "13793.10", "lines": 1},
    },
    {
        "text": """Bill from: Lena's Bakery Ltd
Bill number: B-77
Bill date: Nov 20, 2026
Due: Dec 20, 2026
Croissants x 120 ........ 144.00
Coffee beans 5kg ......... 95.00
Net 239.00
VAT 20% 47.80
Total 286.80 GBP
""",
        "want": {
            "vendor": "Lena's Bakery Ltd",
            "number": "B-77",
            "date": "2026-11-20",
            "due_date": "2026-12-20",
            "total": "286.80",
            "vat": "47.80",
            "lines": 2,
        },
    },
    {
        "text": """ООО «Ромашка»  ИНН 7701234567
Счёт № 2026/15 от 15.11.2026
Услуги по сопровождению 1С за ноябрь      1    18 000,00 ₽    18 000,00 ₽
Итого:                                                18 000,00 ₽
НДС не облагается
Всего к оплате: восемнадцать тысяч рублей 00 копеек
""",
        "want": {
            "vendor": "ООО «Ромашка»",
            "number": "2026/15",
            "date": "2026-11-15",
            "total": "18000",
            "vat": "0",
            "currency": "RUB",
            "lines": 1,
        },
    },
    {
        "text": """Uber Receipt
Thanks for riding, Hamed
Total              ₸2,450
Trip fare          ₸2,100
Booking fee          ₸350
Nov 28, 2026
""",
        "want": {"total": "2450", "currency": "KZT", "date": "2026-11-28"},
    },
    {
        "text": """INVOICE
From                                To
Pixel Studio LLP                    Acme KZ
BIN 190340025491
No. 0042       Date 2026-12-02
Qty  Description            Unit price   Amount
3    Landing page sections  80 000       240 000
1    Copywriting            45 000        45 000
Subtotal                                 285 000
VAT 16%                                   45 600
TOTAL KZT                                330 600
""",
        "want": {
            "vendor": "Pixel Studio LLP",
            "number": "0042",
            "date": "2026-12-02",
            "total": "330600",
            "vat": "45600",
            "currency": "KZT",
            "lines": 2,
        },
    },
    {
        "text": """КАССОВЫЙ ЧЕК
ТОО "Magnum Cash&Carry"
БИН 050540004455
Сахар 1кг          2 шт x 520,00     1 040,00
Масло сливочное    1 шт x 1 890,00   1 890,00
ИТОГ =2 930,00
В т.ч. НДС 16%  =404,14
Дата 21.11.2026
""",
        "want": {
            "vendor": 'ТОО "Magnum Cash&Carry"',
            "total": "2930",
            "vat": "404.14",
            "date": "2026-11-21",
            "currency": "KZT",
            "lines": 2,
        },
    },
    {
        "text": """AWS Billing   Invoice Number: 1923847562   Invoice Date: December 2, 2026
Amazon Web Services EMEA SARL
Charges                                      USD 182.40
VAT                                          USD 0.00
Total for this invoice                       USD 182.40
""",
        "want": {"number": "1923847562", "date": "2026-12-02", "total": "182.40", "vat": "0", "currency": "USD"},
    },
    {
        "text": """ИП «Дизайн Студия»
Счет № 7 от 08.12.2026 г.
Оплатить до 15.12.2026 г.
1. Разработка логотипа — 150 000 тенге
2. Фирменный стиль — 200 000 тенге
Итого: 350 000 тенге, НДС не облагается
""",
        "want": {
            "vendor": "ИП «Дизайн Студия»",
            "number": "7",
            "date": "2026-12-08",
            "due_date": "2026-12-15",
            "total": "350000",
            "vat": "0",
            "currency": "KZT",
            "lines": 2,
        },
    },
    {
        "text": """TAX INVOICE                              Page 1 of 1
Supplier: Caspian Freight LLP, BIN 120940017733
Invoice: CF-2026-118    Date: 07.12.2026    Due date: 06.01.2027
Route Aktau - Almaty, 20ft container      1    1 150 000,00    1 150 000,00
Total excl. VAT                                                1 150 000,00
VAT 16%                                                          184 000,00
Total incl. VAT                                                1 334 000,00
""",
        "want": {
            "vendor": "Caspian Freight LLP",
            "vendor_id": "120940017733",
            "number": "CF-2026-118",
            "date": "2026-12-07",
            "due_date": "2027-01-06",
            "total": "1334000",
            "vat": "184000",
            "lines": 1,
        },
    },
]
