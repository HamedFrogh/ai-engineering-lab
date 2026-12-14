"""Simulated customers for the benchmark: they ask for a service, a day and a time in Russian, Kazakh or
English, in varied phrasings, answer the assistant's questions, and pick from offered slots.

The phrasings are written independently of the parser's word lists where possible, but they are still written
by the same author, so the success rate measures coverage of common phrasing, not of every real customer.
"""

from __future__ import annotations

import random
from datetime import date, datetime, time, timedelta

from .config import WEEKDAYS, Business
from .texts import MONTHS

SERVICE_WORDS = {
    "haircut": {
        "ru": ["стрижку", "женскую стрижку", "подстричься"],
        "kk": ["шаш қию", "әйелдер шаш қиюы"],
        "en": ["a haircut", "a women's haircut", "a hair cut"],
    },
    "mens_cut": {"ru": ["мужскую стрижку"], "kk": ["ерлер шаш қиюы"], "en": ["a men's haircut", "a barber cut"]},
    "manicure": {
        "ru": ["маникюр", "маникюр с покрытием"],
        "kk": ["маникюр", "тырнақ"],
        "en": ["a manicure", "nails", "gel polish"],
    },
    "pedicure": {"ru": ["педикюр"], "kk": ["педикюр"], "en": ["a pedicure"]},
    "coloring": {"ru": ["окрашивание", "покраску волос"], "kk": ["шаш бояу"], "en": ["hair coloring", "a color"]},
    "brows": {"ru": ["коррекцию бровей", "брови"], "kk": ["қас түзету"], "en": ["brows", "eyebrow shaping"]},
}
WD = {
    "ru": ["в понедельник", "во вторник", "в среду", "в четверг", "в пятницу", "в субботу", "в воскресенье"],
    "kk": ["дүйсенбі", "сейсенбі", "сәрсенбі", "бейсенбі", "жұма", "сенбі", "жексенбі"],
    "en": ["on Monday", "on Tuesday", "on Wednesday", "on Thursday", "on Friday", "on Saturday", "on Sunday"],
}
RU_MONTHS_GEN = [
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
OPENERS = {
    "ru": [
        "Здравствуйте! Можно записаться на {svc} {day} {time}?",
        "Хочу на {svc} {day} {time}",
        "Добрый день, есть окно на {svc} {day} {time}?",
        "{svc} {day} {time} можно?",
        "Запишите меня на {svc} {day} {time}",
    ],
    "kk": [
        "Сәлеметсіз бе! {day} {time} {svc} жазылуға бола ма?",
        "{day} {time} {svc} бар ма?",
        "{svc} {day} {time} жазып беріңізші",
        "Сәлем, {day} {time} {svc} бос уақыт бар ма?",
    ],
    "en": [
        "Hi, can I book {svc} {day} {time}?",
        "Hello! I'd like {svc} {day} {time}",
        "Do you have a free slot for {svc} {day} {time}?",
        "{svc} {day} {time} please",
    ],
}
NAMES = {
    "ru": ["Алия", "Мадина", "Ерлан", "Светлана", "Арман"],
    "kk": ["Әлия", "Ақбота", "Нұрлан", "Гүлнар", "Дәулет"],
    "en": ["Sam", "Anna", "John", "Maria", "Alex"],
}
CONTACT = {
    "ru": ["{n}, {p}", "Меня зовут {n}, телефон {p}", "{n} {p}"],
    "kk": ["{n}, {p}", "Менің атым {n}, нөмірім {p}", "{n} {p}"],
    "en": ["{n}, {p}", "I'm {n}, {p}", "My name is {n}, phone {p}"],
}
YES = {
    "ru": ["да", "Да, верно", "подтверждаю"],
    "kk": ["иә", "Иә, дұрыс", "жарайды"],
    "en": ["yes", "Yes, that's right", "ok"],
}
PARTS = {
    "ru": {"morning": "утром", "afternoon": "после обеда", "evening": "вечером"},
    "kk": {"morning": "таңертең", "afternoon": "түстен кейін", "evening": "кешке"},
    "en": {"morning": "in the morning", "afternoon": "in the afternoon", "evening": "in the evening"},
}
PART_HOURS = {"morning": (9, 12), "afternoon": (12, 17), "evening": (17, 21)}


def phone(rng: random.Random) -> str:
    n = "7" + "".join(str(rng.randrange(10)) for _ in range(9))
    style = rng.randrange(3)
    if style == 0:
        return f"+7 {n[:3]} {n[3:6]} {n[6:8]} {n[8:]}"
    if style == 1:
        return "8" + n
    return f"+7({n[:3]}){n[3:6]}-{n[6:8]}-{n[8:]}"


def day_phrase(d: date, today: date, lang: str, rng: random.Random) -> str:
    delta = (d - today).days
    opts = []
    if delta == 1:
        opts.append({"ru": "завтра", "kk": "ертең", "en": "tomorrow"}[lang])
    if delta == 2:
        opts.append({"ru": "послезавтра", "kk": "бүрсігүні", "en": "the day after tomorrow"}[lang])
    if 0 < delta < 7:
        opts.append(WD[lang][d.weekday()])
    opts.append(
        {
            "ru": f"{d.day} {RU_MONTHS_GEN[d.month - 1]}",
            "kk": f"{d.day} {MONTHS['kk'][d.month - 1]}",
            "en": f"on {MONTHS['en'][d.month - 1]} {d.day}",
        }[lang]
    )
    if lang != "kk":
        opts.append(f"{d.day:02d}.{d.month:02d}")
    return rng.choice(opts)


def time_phrase(t: time, lang: str, rng: random.Random) -> str:
    if lang == "en":
        h12 = t.hour % 12 or 12
        return rng.choice(
            [f"at {t:%H:%M}", f"at {h12}{'' if not t.minute else f':{t.minute:02d}'}{'pm' if t.hour >= 12 else 'am'}"]
        )
    if lang == "kk":
        return rng.choice([f"сағат {t:%H:%M}", f"{t:%H:%M}"])
    return rng.choice([f"в {t:%H:%M}", f"на {t:%H:%M}", f"к {t:%H:%M}"])


def scenario(b: Business, now: datetime, rng: random.Random) -> dict:
    lang = rng.choice(["ru", "kk", "en"])
    svc = rng.choice(list(SERVICE_WORDS))
    for _ in range(100):
        d = now.date() + timedelta(days=rng.randint(1, 10))
        if d in b.closed_dates:
            continue
        workers = [s for s in b.staff_for(svc) if WEEKDAYS[d.weekday()] in s.hours]
        if workers:
            break
    st = rng.choice(workers)
    a, z = st.hours[WEEKDAYS[d.weekday()]]
    kind = rng.choices(["time", "part", "none"], [0.6, 0.25, 0.15])[0]
    wanted_time = None
    part = None
    if kind == "time":
        mins = rng.randrange(a.hour * 60 + a.minute, z.hour * 60 + z.minute - b.services[svc].minutes + 1, 15)
        wanted_time = time(mins // 60, mins % 60)
    elif kind == "part":
        part = rng.choice([p for p, (h0, h1) in PART_HOURS.items() if h0 < z.hour and h1 > a.hour] or ["afternoon"])
    tp = time_phrase(wanted_time, lang, rng) if wanted_time else (PARTS[lang][part] if part else "")
    opener = rng.choice(OPENERS[lang]).format(
        svc=rng.choice(SERVICE_WORDS[svc][lang]), day=day_phrase(d, now.date(), lang, rng), time=tp
    )
    opener = " ".join(opener.split())
    return {
        "lang": lang,
        "service": svc,
        "day": d,
        "time": wanted_time,
        "part": part,
        "opener": opener,
        "name": rng.choice(NAMES[lang]),
        "phone": phone(rng),
        "contact_style": rng.randrange(3),
    }
