"""Rule-based understanding of booking messages in Russian, Kazakh and English. No model, no network.

parse() returns the intent and whatever slots it can find: service, staff, date, time (or a part of day),
phone, name, and a yes/no answer. The dialog asks for anything missing, so the parser only has to be right,
not complete. An optional LLM fallback (llm.py) fills the gaps for phrasing these rules do not cover.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from .config import Business

KK_LETTERS = set("әғқңөұүһі")

MONTHS = {
    "января": 1,
    "январь": 1,
    "февраля": 2,
    "марта": 3,
    "апреля": 4,
    "мая": 5,
    "июня": 6,
    "июля": 7,
    "августа": 8,
    "сентября": 9,
    "октября": 10,
    "ноября": 11,
    "декабря": 12,
    "қаңтар": 1,
    "ақпан": 2,
    "наурыз": 3,
    "сәуір": 4,
    "мамыр": 5,
    "маусым": 6,
    "шілде": 7,
    "тамыз": 8,
    "қыркүйек": 9,
    "қазан": 10,
    "қараша": 11,
    "желтоқсан": 12,
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}
MONTH_ALT = "|".join(sorted(MONTHS, key=len, reverse=True))
WEEKDAY_WORDS = {
    0: ["понедельник", "пн", "дүйсенбі", "monday", "mon"],
    1: ["вторник", "вт", "сейсенбі", "tuesday", "tue"],
    2: ["среду", "среда", "ср", "сәрсенбі", "wednesday", "wed"],
    3: ["четверг", "чт", "бейсенбі", "thursday", "thu"],
    4: ["пятницу", "пятница", "пт", "жұма", "friday", "fri", "pyatnic"],
    5: ["субботу", "суббота", "сб", "сенбі", "saturday", "sat"],
    6: ["воскресенье", "вс", "жексенбі", "sunday", "sun"],
}
HOUR_GEN = [
    "первого",
    "второго",
    "третьего",
    "четвертого",
    "пятого",
    "шестого",
    "седьмого",
    "восьмого",
    "девятого",
    "десятого",
    "одиннадцатого",
    "двенадцатого",
]
RELATIVE = {
    0: ["сегодня", "бүгін", "today", "tonight", "segodnya"],
    1: ["завтра", "ертең", "tomorrow", "tmrw", "tmr", "zavtra"],
    2: ["послезавтра", "бүрсігүні", "day after tomorrow", "poslezavtra"],
}
PARTS = {  # part of day -> (from, to)
    "morning": (["утром", "утро", "с утра", "таңертең", "таңғы", "morning"], (time(9), time(12))),
    "afternoon": (["днем", "днём", "после обеда", "түстен кейін", "күндіз", "afternoon"], (time(12), time(17))),
    "evening": (["вечером", "вечер", "кешке", "кеш", "evening", "after work"], (time(17), time(21))),
}
INTENT_WORDS = {
    "cancel": [
        "отмен",
        "отказ",
        "не приду",
        "не смогу",
        "бас тарт",
        "болдырма",
        "бармаймын",
        "cancel",
        "can't come",
        "cannot come",
    ],
    "reschedule": [
        "перенес",
        "перенест",
        "другое время",
        "ауыстыр",
        "басқа уақыт",
        "reschedule",
        "move my",
        "change my",
        "another time",
    ],
    "prices": ["цен", "сколько стоит", "стоимост", "прайс", "баға", "қанша тұрады", "price", "how much", "cost"],
    "my_bookings": [
        "мои записи",
        "моя запись",
        "когда я записан",
        "менің жазылуым",
        "my booking",
        "my appointment",
        "when is my",
    ],
    "human": [
        "администратор",
        "оператор",
        "человек",
        "позвон",
        "әкімші",
        "адам",
        "human",
        "manager",
        "call me",
        "real person",
    ],
    "book": [
        "запис",
        "записать",
        "хочу",
        "можно",
        "свобод",
        "окно",
        "жазыл",
        "жазып",
        "бос",
        "уақыт бар",
        "book",
        "appointment",
        "available",
        "free slot",
        "slot",
        "any time",
        "can i",
        "i want",
        "i'd like",
    ],
    "greeting": ["привет", "здравствуйте", "добрый", "сәлем", "сәлеметсіз", "hello", "hi", "hey", "good morning"],
}
YES = [
    "да",
    "ага",
    "конечно",
    "подтверждаю",
    "верно",
    "ок",
    "окей",
    "иә",
    "ия",
    "жарайды",
    "дұрыс",
    "yes",
    "yep",
    "yeah",
    "sure",
    "ok",
    "okay",
    "confirm",
    "correct",
    "+",
]
NO = ["нет", "не надо", "неверно", "жоқ", "керек емес", "no", "nope", "wrong", "don't"]


@dataclass
class Parsed:
    lang: str
    intent: str | None = None
    service: str | None = None
    staff: str | None = None
    day: date | None = None
    at: time | None = None
    window: tuple[time, time] | None = None
    phone: str | None = None
    name: str | None = None
    yes: bool | None = None
    choice: int | None = None
    notes: list[str] = field(default_factory=list)
    raw: str = ""


def detect_lang(text: str) -> str:
    low = text.lower()
    if any(ch in KK_LETTERS for ch in low):
        return "kk"
    if re.search(r"[а-яё]", low):
        return "ru"
    return "en"


def _has(low: str, word: str) -> bool:
    if len(word) <= 3 or word in ("+",):
        return re.search(rf"(?<![\w]){re.escape(word)}(?![\w])", low) is not None
    return re.search(rf"(?<![\w]){re.escape(word)}", low) is not None  # word start, any ending (case forms)


def _phone(text: str) -> str | None:
    digits = re.sub(r"[^\d+]", "", text)
    m = re.search(r"(?:\+?7|8)(7\d{9})", digits)
    return "+7" + m.group(1) if m else None


def _time(low: str) -> tuple[time | None, list[str]]:
    notes = []
    dotted = re.findall(r"(?<![\d.])(\d{1,2})\.(\d{2})(?![\d.])", low)
    if len(dotted) == 2 and int(dotted[1][0]) < 24 and int(dotted[1][1]) < 60:  # "18.12 14.00": date, then time
        return time(int(dotted[1][0]), int(dotted[1][1])), notes
    # 14:30 always; 14.30 only after a time word or before am/pm, since 22.12 is usually a date
    m = (
        re.search(r"(?<![\d.])(\d{1,2}):(\d{2})(?![\d.])\s*(am|pm)?", low)
        or re.search(r"(?:\b(?:в|к|на|at|около|сағат)\s+)(\d{1,2})\.(\d{2})(?![\d.])\s*(am|pm)?", low)
        or re.search(r"(?<![\d.])(\d{1,2})\.(\d{2})\s*(am|pm)\b", low)
    )
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        if m.group(3) == "pm" and h < 12:
            h += 12
        if h < 24 and mi < 60:
            return time(h, mi), notes
    m = re.search(r"\b(?:в|к|at|v)\s+(\d{1,2})\s+(\d{2})\b(?!\s*(?:" + MONTH_ALT + "))", low)  # "в 18 30"
    if m and int(m.group(1)) < 24 and int(m.group(2)) < 60:
        return time(int(m.group(1)), int(m.group(2))), notes
    if re.search(r"\b(?:noon|midday|полдень|полудню|түс кезінде|талтүс)", low):
        return time(12), notes
    m = re.search(r"\bпол\s*(" + "|".join(HOUR_GEN) + ")", low)  # "пол третьего" = 2:30
    if m:
        h = HOUR_GEN.index(m.group(1))  # index 0 = "первого" -> 00:30 -> salon hours: 12:30
        return time(h + 12 if h < 9 else h, 30), notes
    m = re.search(r"(?<!\d)(\d{1,2})\s*(am|pm)\b", low)
    if m:
        h = int(m.group(1)) % 12 + (12 if m.group(2) == "pm" else 0)
        return time(h), notes
    m = re.search(
        r"(?:\bв|\bк|\bat|сағат|around|около|\bv)\s+(\d{1,2})(?![\d.:])(?:\s*(?:час|ч|сағат|o'clock|утра|вечера|дня))?",
        low,
    ) or re.search(r"\bна\s+(\d{1,2})\s*(?=утра|вечера|дня|час)", low)
    if m:
        h = int(m.group(1))
        tail = low[m.end() : m.end() + 8]
        if "утра" in low[m.end() : m.end() + 6]:
            return time(h), notes
        if h < 9 and ("вечера" in tail or "дня" in tail or h <= 8):
            h += 12  # "в 5" at a salon means 17:00, not 05:00
            notes.append("assumed_pm")
        if h < 24:
            return time(h), notes
    m = re.search(r"(?<![\d.:])(\d{1,2})-?(?:те|та|де|да|не|ге)\b", low)  # Kazakh "сағат 3-те"
    if m and "сағат" in low:
        h = int(m.group(1))
        return time(h + 12 if h < 9 else h), notes
    return None, notes


def _date(low: str, today: date) -> date | None:
    for days in (2, 1, 0):
        if any(_has(low, w) for w in RELATIVE[days]):
            return today + timedelta(days=days)
    pairs = [(m.group(1), m.group(2)) for m in re.finditer(r"(?<![\d:])(\d{1,2})\s+([a-zа-яәғқңөұүһі]+)", low)]
    pairs += [(m.group(2), m.group(1)) for m in re.finditer(r"([a-z]+)\s+(\d{1,2})(?![\d:])", low)]
    for day_s, mon_s in pairs:
        mon = MONTHS.get(mon_s) or next((v for k, v in MONTHS.items() if len(k) > 4 and mon_s.startswith(k[:5])), None)
        if mon:
            d = date(today.year, mon, min(int(day_s), 28 if mon == 2 else 31))
            return d if d >= today else date(today.year + 1, mon, d.day)
    m = re.search(r"(?<![\d:.])(\d{1,2})(?:-?(?:го|е|ое|ого)|st|nd|rd|th)\b", low)  # "19го", "the 19th"
    if m and 1 <= int(m.group(1)) <= 31:
        d = _on_day(today, int(m.group(1)))
        if d:
            return d
    m = re.search(r"(?<![\d:])(?<!в )(?<!к )(?<!at )(\d{1,2})[./](\d{1,2})(?:[./](\d{2,4}))?(?![\d:])(?!\s*[ap]m)", low)
    if m and int(m.group(2)) <= 12 and int(m.group(1)) <= 31:
        y = int(m.group(3)) if m.group(3) else today.year
        y = y + 2000 if y < 100 else y
        d = date(y, int(m.group(2)), int(m.group(1)))
        return d if d >= today or m.group(3) else date(y + 1, d.month, d.day)
    for wd, words in WEEKDAY_WORDS.items():
        if any(_has(low, w) for w in words):
            ahead = (wd - today.weekday()) % 7
            if ahead == 0 and not any(_has(low, w) for w in RELATIVE[0]):
                ahead = 7 if ("след" in low or "next" in low or "келесі" in low) else 0
            return today + timedelta(days=ahead)
    return None


def _on_day(today: date, day: int) -> date | None:
    """The next date with this day of the month (this month, else next)."""
    for k in range(2):
        y, m = today.year + (today.month + k - 1) // 12, (today.month + k - 1) % 12 + 1
        try:
            d = date(y, m, day)
        except ValueError:
            continue
        if d >= today:
            return d
    return None


def match_service(low: str, b: Business) -> str | None:
    best, best_len = None, 0
    for s in b.services.values():
        for alias in [*s.aliases, *(n.lower() for n in s.names.values())]:
            if _has(low, alias.lower()) and len(alias) > best_len:
                best, best_len = s.id, len(alias)
    return best


def match_staff(low: str, b: Business) -> str | None:
    for st in b.staff.values():
        if any(_has(low, n) for n in st.names):
            return st.id
    return None


def parse(text: str, b: Business, now: datetime, lang: str | None = None) -> Parsed:
    low = " ".join(text.lower().replace("ё", "е").split())
    p = Parsed(lang or detect_lang(text), raw=text)
    p.phone = _phone(text)
    stripped = re.sub(r"[\d+()\-\s]{10,}", " ", low) if p.phone else low
    p.service = match_service(stripped, b)
    p.staff = match_staff(stripped, b)
    p.day = _date(stripped, now.date())
    p.at, p.notes = _time(stripped)
    for _, (words, window) in PARTS.items():
        if any(_has(stripped, w) for w in words):
            p.window = window
            break
    m = re.fullmatch(r"\s*(\d)\s*[.)]?\s*", stripped)
    if m:
        p.choice = int(m.group(1))
    words = re.findall(r"[\w+']+", stripped)
    if words and len(words) <= 4:
        if any(_has(stripped, w) for w in NO):
            p.yes = False
        elif any(_has(stripped, w) for w in YES):
            p.yes = True
    m = re.search(
        r"(?:меня зовут|я\s|мое имя|менің атым|атым|my name is|i am|i'm|this is)\s+"
        r"([A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі\-]+)",
        text,
        re.IGNORECASE,
    )
    if m:
        p.name = m.group(1).capitalize()
    for intent, ws in INTENT_WORDS.items():
        if any(_has(stripped, w) for w in ws):
            p.intent = intent
            break
    for faq in b.faq:
        if p.intent in (None, "greeting") and any(_has(stripped, k) for k in faq["keys"]):
            p.intent = "faq:" + faq["answer"]
    if p.intent in (None, "greeting") and (p.service or p.day or p.at or p.window):
        p.intent = "book"
    return p
