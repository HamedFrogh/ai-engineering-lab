"""Every sentence the assistant says, in Russian, Kazakh and English."""

from __future__ import annotations

from datetime import datetime

MONTHS = {
    "ru": [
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
    ],
    "kk": [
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
    ],
    "en": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
}
DAYS = {
    "ru": ["пн", "вт", "ср", "чт", "пт", "сб", "вс"],
    "kk": ["дс", "сс", "ср", "бс", "жм", "сн", "жс"],
    "en": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
}

T = {
    "greet": {
        "ru": "Здравствуйте! Это {biz}. Я помогу записаться, перенести или отменить запись. Что вас интересует?",
        "kk": "Сәлеметсіз бе! Бұл {biz}. Жазылуға, уақытты ауыстыруға не бас тартуға көмектесемін. Не қажет?",
        "en": "Hello! This is {biz}. I can book, move or cancel an appointment. What would you like?",
    },
    "ask_service": {
        "ru": "На какую услугу записать?\n{menu}",
        "kk": "Қай қызметке жазайын?\n{menu}",
        "en": "Which service would you like?\n{menu}",
    },
    "ask_day": {
        "ru": "На какой день? Например: завтра, в пятницу, 20 декабря.",
        "kk": "Қай күнге? Мысалы: ертең, жұма, 20 желтоқсан.",
        "en": "Which day? For example: tomorrow, Friday, Dec 20.",
    },
    "offers": {
        "ru": "{service}, {day}. Свободно:\n{list}\nНапишите номер или другое время.",
        "kk": "{service}, {day}. Бос уақыт:\n{list}\nНөмірін немесе басқа уақытты жазыңыз.",
        "en": "{service}, {day}. Free times:\n{list}\nReply with a number or another time.",
    },
    "taken": {
        "ru": "{time} уже занято. Ближайшее свободное:\n{list}\nНапишите номер.",
        "kk": "{time} бос емес. Ең жақын бос уақыт:\n{list}\nНөмірін жазыңыз.",
        "en": "{time} is taken. The nearest free times:\n{list}\nReply with a number.",
    },
    "no_window": {
        "ru": "В это время дня свободных окон нет.",
        "kk": "Бұл уақытта бос орын жоқ.",
        "en": "Nothing is free at that time of day.",
    },
    "none_that_day": {
        "ru": "На {day} мест нет. Ближайшее свободное:\n{list}\nНапишите номер, или 0, чтобы встать в лист ожидания "
        "на {day}.",
        "kk": "{day} күні бос орын жоқ. Ең жақын бос уақыт:\n{list}\nНөмірін жазыңыз, немесе {day} күніне "
        "күту тізіміне тұру үшін 0 деп жазыңыз.",
        "en": "Nothing is free on {day}. The nearest free times:\n{list}\nReply with a number, or 0 to join the "
        "waitlist for {day}.",
    },
    "closed": {
        "ru": "В этот день мы не работаем.",
        "kk": "Бұл күні біз жұмыс істемейміз.",
        "en": "We are closed that day.",
    },
    "too_soon": {
        "ru": "Это слишком скоро, записываем минимум за {min} минут.",
        "kk": "Бұл тым жақын уақыт, кемінде {min} минут бұрын жазамыз.",
        "en": "That is too soon; we book at least {min} minutes ahead.",
    },
    "too_far": {
        "ru": "Записываем не дальше чем на {days} дней вперёд.",
        "kk": "{days} күннен артық алдын ала жазбаймыз.",
        "en": "We take bookings up to {days} days ahead.",
    },
    "ask_contact": {
        "ru": "Как вас зовут и какой номер телефона? Например: Алия, +7 701 123 45 67",
        "kk": "Атыңыз кім және телефон нөміріңіз? Мысалы: Әлия, +7 701 123 45 67",
        "en": "What is your name and phone number? For example: Aliya, +7 701 123 45 67",
    },
    "ask_phone": {
        "ru": "Напишите, пожалуйста, номер телефона, на который была запись.",
        "kk": "Жазылған телефон нөміріңізді жазыңыз.",
        "en": "Please send the phone number the booking is under.",
    },
    "confirm": {
        "ru": "Записываю: {service}, {when}, мастер {staff}, {price}. Всё верно?",
        "kk": "Жазамын: {service}, {when}, шебер {staff}, {price}. Дұрыс па?",
        "en": "Booking: {service}, {when} with {staff}, {price}. Is that right?",
    },
    "booked": {
        "ru": "Готово! Вы записаны: {service}, {when}, мастер {staff}. Номер записи {id}. Напомню заранее. "
        "Чтобы отменить, напишите «отменить».",
        "kk": "Дайын! Сіз жазылдыңыз: {service}, {when}, шебер {staff}. Жазылу нөмірі {id}. Алдын ала еске саламын. "
        "Бас тарту үшін «бас тарту» деп жазыңыз.",
        "en": "Done! You're booked: {service}, {when} with {staff}. Booking number {id}. I'll remind you before. "
        'To cancel, write "cancel".',
    },
    "what_change": {
        "ru": "Хорошо, что изменить? Напишите другой день или время.",
        "kk": "Жарайды, нені өзгертейін? Басқа күнді немесе уақытты жазыңыз.",
        "en": "OK, what should I change? Send another day or time.",
    },
    "no_bookings": {
        "ru": "На этот номер нет предстоящих записей.",
        "kk": "Бұл нөмірге алдағы жазылу жоқ.",
        "en": "There are no upcoming bookings for this number.",
    },
    "which_booking": {
        "ru": "Какую запись?\n{list}\nНапишите номер.",
        "kk": "Қай жазылуды?\n{list}\nНөмірін жазыңыз.",
        "en": "Which booking?\n{list}\nReply with a number.",
    },
    "confirm_cancel": {
        "ru": "Отменить запись: {service}, {when}?",
        "kk": "Жазылудан бас тартасыз ба: {service}, {when}?",
        "en": "Cancel this booking: {service}, {when}?",
    },
    "cancelled": {
        "ru": "Запись отменена. Будем рады видеть вас в другой раз!",
        "kk": "Жазылу тоқтатылды. Басқа уақытта күтеміз!",
        "en": "Your booking is cancelled. Hope to see you another time!",
    },
    "too_late_to_cancel": {
        "ru": "До записи меньше {h} ч, отменить онлайн уже нельзя. Я передал администратору, с вами свяжутся.",
        "kk": "Жазылуға {h} сағаттан аз қалды, онлайн бас тарту мүмкін емес. Әкімшіге хабарладым, сізбен хабарласады.",
        "en": "The booking is less than {h} hours away, so it can't be cancelled online. I've told the front desk; "
        "they'll contact you.",
    },
    "ask_new_time": {
        "ru": "На какой день и время перенести {service}?",
        "kk": "{service} қай күн мен уақытқа ауыстырайын?",
        "en": "Which day and time should I move the {service} to?",
    },
    "moved": {
        "ru": "Перенёс: {service}, {when}, мастер {staff}.",
        "kk": "Ауыстырдым: {service}, {when}, шебер {staff}.",
        "en": "Moved: {service}, {when} with {staff}.",
    },
    "prices": {
        "ru": "Наши цены:\n{menu}",
        "kk": "Біздің бағалар:\n{menu}",
        "en": "Our prices:\n{menu}",
    },
    "human": {
        "ru": "Передал администратору, вам ответят в рабочее время.",
        "kk": "Әкімшіге хабарладым, жұмыс уақытында жауап береді.",
        "en": "I've passed this to the front desk; they'll reply during opening hours.",
    },
    "waitlisted": {
        "ru": "Добавил вас в лист ожидания на {day}. Если место освободится, сразу напишу.",
        "kk": "{day} күніне күту тізіміне қостым. Орын босаса, бірден жазамын.",
        "en": "You're on the waitlist for {day}. If a slot opens, I'll message you right away.",
    },
    "client_overlap": {
        "ru": "У вас уже есть запись на это время.",
        "kk": "Бұл уақытта сізде жазылу бар.",
        "en": "You already have a booking at that time.",
    },
    "not_understood": {
        "ru": "Извините, не понял. Можно написать, например: «маникюр завтра в 15:00» или «отменить запись».",
        "kk": "Кешіріңіз, түсінбедім. Мысалы: «ертең сағат 15:00 маникюр» немесе «бас тарту» деп жазыңыз.",
        "en": 'Sorry, I didn\'t get that. Try for example "manicure tomorrow at 3pm" or "cancel my booking".',
    },
    "reminder": {
        "ru": "Напоминаем: {service}, {when}, мастер {staff}, {biz}. Если планы изменились, напишите «отменить».",
        "kk": "Еске саламыз: {service}, {when}, шебер {staff}, {biz}. Жоспар өзгерсе, «бас тарту» деп жазыңыз.",
        "en": 'Reminder: {service}, {when} with {staff} at {biz}. If your plans changed, write "cancel".',
    },
    "waitlist_offer": {
        "ru": "Освободилось место: {service}, {when}. Хотите записаться? Напишите «да».",
        "kk": "Орын босады: {service}, {when}. Жазылғыңыз келе ме? «иә» деп жазыңыз.",
        "en": 'A slot opened up: {service}, {when}. Would you like it? Reply "yes".',
    },
}


def say(key: str, lang: str, **kw) -> str:
    return T[key].get(lang, T[key]["en"]).format(**kw)


def fmt_day(d, lang: str) -> str:
    if lang == "en":
        return f"{DAYS['en'][d.weekday()]} {d.day} {MONTHS['en'][d.month - 1]}"
    if lang == "kk":
        return f"{d.day} {MONTHS['kk'][d.month - 1]} ({DAYS['kk'][d.weekday()]})"
    return f"{DAYS['ru'][d.weekday()]}, {d.day} {MONTHS['ru'][d.month - 1]}"


def fmt_when(t: datetime, lang: str) -> str:
    return f"{fmt_day(t.date(), lang)} {t:%H:%M}"
