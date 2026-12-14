from datetime import datetime, timedelta

from conftest import NOW


def chat(dialog, key, *msgs, now=NOW):
    out = []
    for m in msgs:
        out.append(dialog.handle(key, m, now))
    return out


def test_russian_booking_end_to_end(dialog, engine):
    r = chat(dialog, "web:a", "Здравствуйте! Можно на маникюр завтра в 11:00?", "Алия, +7 701 123 45 67", "да")
    assert "телефон" in r[0]  # the free time was taken as asked; next comes name and phone
    assert "Маникюр" in r[1]
    bk = engine.upcoming("+77011234567", NOW)
    assert len(bk) == 1 and bk[0]["start"] == "2026-12-15T11:00" and bk[0]["lang"] == "ru"


def test_taken_time_offers_numbered_choices(dialog, engine):
    engine.book("pedicure", datetime(2026, 12, 15, 11), "X", "+77010000000", NOW, "dana")
    first = dialog.handle("web:b", "pedicure tomorrow at 11:00", NOW)
    assert "1)" in first and "taken" in first.lower()
    chat(dialog, "web:b", "2", "Sam +77017654321", "yes")
    assert len(engine.upcoming("+77017654321", NOW)) == 1


def test_kazakh_part_of_day(dialog, engine):
    first = dialog.handle("web:c", "Сәлеметсіз бе! Ертең кешке шаш қию бар ма?", NOW)
    assert "1)" in first
    chat(dialog, "web:c", "1", "Әлия, 87011112233", "иә")
    bk = engine.upcoming("+77011112233", NOW)[0]
    assert bk["service"] == "haircut" and int(bk["start"][11:13]) >= 17 and bk["lang"] == "kk"


def test_missing_service_is_asked(dialog):
    r = dialog.handle("web:d", "можно завтра в 12?", NOW)
    assert "Маникюр" in r and "Педикюр" in r  # the menu with prices


def test_cancel_and_reschedule_by_chat(dialog, engine):
    chat(dialog, "web:e", "manicure tomorrow at 11:00", "Sam, +77010001122", "yes")
    bid = engine.upcoming("+77010001122", NOW)[0]["id"]
    later = NOW + timedelta(minutes=5)
    r = chat(dialog, "web:e", "can I reschedule?", "17.12 at 12:00", now=later)
    assert "12:00" in r[-1] and engine.get(bid)["start"] == "2026-12-17T12:00"
    chat(dialog, "web:e", "I need to cancel", "yes", now=later)
    assert engine.get(bid)["status"] == "cancelled"


def test_closed_day(dialog):
    assert "не работаем" in dialog.handle("web:f", "маникюр 16 декабря", NOW)


def test_full_day_offers_waitlist(dialog, engine):
    from datetime import date

    day = date(2026, 12, 15)
    n = 0
    while slots := engine.available("brows", day, NOW):
        engine.book("brows", slots[0].start, "X", f"+7701{n:07d}", NOW, slots[0].staff)
        n += 1
    r = dialog.handle("web:w", "брови завтра", NOW)
    assert "0" in r and "1)" in r  # other days offered, 0 = waitlist
    chat(dialog, "web:w", "0", "Мадина +77015554433")
    assert engine.db.execute("SELECT COUNT(*) FROM waitlist WHERE phone='+77015554433'").fetchone()[0] == 1


def test_human_handoff_is_logged(dialog, engine):
    dialog.handle("web:g", "позовите администратора пожалуйста", NOW)
    assert engine.db.execute("SELECT COUNT(*) FROM handoffs").fetchone()[0] == 1


def test_prices_and_faq(dialog):
    assert "7 000" in dialog.handle("web:h", "сколько стоит маникюр?", NOW)
    assert dialog.handle("web:i", "where are you located?", NOW)


def test_reminder_text_in_customer_language(dialog, engine):
    chat(dialog, "web:j", "manicure tomorrow at 11:00", "Sam, +77010009988", "yes")
    bk = engine.upcoming("+77010009988", NOW)[0]
    txt = dialog.reminder_text(bk)
    assert "Manicure" in txt and "11:00" in txt
