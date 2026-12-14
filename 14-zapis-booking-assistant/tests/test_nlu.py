from datetime import date, time

import pytest
from conftest import NOW

from zapis.messy import HELD_OUT
from zapis.nlu import detect_lang, parse


@pytest.mark.parametrize(
    "text,service,day,at",
    [
        ("Здравствуйте! Можно на маникюр завтра в 15:30?", "manicure", date(2026, 12, 15), time(15, 30)),
        ("педикюр 19 декабря в 5", "pedicure", date(2026, 12, 19), time(17)),
        ("Ертең сағат 3-те шаш қию бар ма?", "haircut", date(2026, 12, 15), time(15)),
        ("19 желтоқсан таңертең педикюр", "pedicure", date(2026, 12, 19), None),  # таңертең is not ертең
        ("a pedicure 22.12 at 2:45pm please", "pedicure", date(2026, 12, 22), time(14, 45)),
        ("стрижка 18.12 14.00", "haircut", date(2026, 12, 18), time(14)),
        ("men's haircut on Friday at noon", "mens_cut", date(2026, 12, 18), time(12)),
        ("manikyur zavtra v 5", "manicure", date(2026, 12, 15), time(17)),
        ("педикюр в субботу в пол третьего", "pedicure", date(2026, 12, 19), time(14, 30)),
        ("eyebrows on the 23rd", "brows", date(2026, 12, 23), None),
    ],
)
def test_reads_service_day_time(biz, text, service, day, at):
    p = parse(text, biz, NOW)
    assert (p.service, p.day, p.at) == (service, day, at)
    assert p.intent == "book"


def test_language():
    assert detect_lang("Сәлеметсіз бе") == "kk"
    assert detect_lang("Здравствуйте") == "ru"
    assert detect_lang("hello") == "en"


@pytest.mark.parametrize(
    "text,intent",
    [
        ("хочу отменить запись", "cancel"),
        ("Жазылуды ауыстыруға бола ма?", "reschedule"),
        ("how much is a manicure?", "prices"),
        ("позовите администратора", "human"),
        ("где вы находитесь?", "faq:address"),
    ],
)
def test_intents(biz, text, intent):
    assert parse(text, biz, NOW).intent == intent


def test_phone_and_parts_of_day(biz):
    p = parse("Алия, 8 (701) 123-45-67", biz, NOW)
    assert p.phone == "+77011234567"
    assert parse("manicure tomorrow evening", biz, NOW).window == (time(17), time(21))


def test_weekday_today_and_next(biz):
    assert parse("маникюр в понедельник", biz, NOW).day == date(2026, 12, 14)
    assert parse("маникюр в следующий понедельник", biz, NOW).day == date(2026, 12, 21)


def test_held_out_messy_score(biz):
    right = 0
    for text, svc, day, at in HELD_OUT:
        p = parse(text, biz, NOW)
        right += (p.service, p.day and p.day.isoformat(), p.at and p.at.strftime("%H:%M")) == (svc, day, at)
    assert right / len(HELD_OUT) >= 0.8
