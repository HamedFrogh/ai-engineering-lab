"""A summarizer with no AI model: it runs anywhere, costs nothing and never invents anything, because every
item it returns is a sentence (or part of one) that was actually said, with the time it was said.

- Key points: the sentences that carry the most of the recording's important words, picked so they don't
  repeat each other, in the order they were said.
- Action items: sentences where someone is asked or promises to do something (English and Russian patterns),
  with the owner's name and the deadline when they are said.
- Decisions: "we decided", "let's go with", "договорились" and the like.
- Open questions: questions nobody answered, and things called open or unclear.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from ..transcribe.base import Segment
from .text import Sentence, clock, content_words, language, overlap, sentences, stem, tidy

# ---------------------------------------------------------------------------------------------- names
NOT_NAMES = set(
    [
        "I",
        "We",
        "You",
        "They",
        "He",
        "She",
        "It",
        "This",
        "That",
        "These",
        "Those",
        "So",
        "And",
        "But",
        "Then",
        "Okay",
        "OK",
        "Ok",
        "Well",
        "Also",
        "Maybe",
        "Everyone",
        "Everybody",
        "Somebody",
        "Someone",
        "Nobody",
        "Anyone",
        "Let",
        "Let's",
        "Yes",
        "No",
        "Yeah",
        "Right",
        "Now",
        "Today",
        "Tomorrow",
        "Tonight",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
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
        "The",
        "A",
        "An",
        "If",
        "When",
        "After",
        "Before",
        "Our",
        "My",
        "Your",
        "Their",
        "His",
        "Her",
        "Please",
        "Thanks",
        "Thank",
        "Great",
        "Good",
        "Sure",
        "Next",
        "First",
        "Last",
        "Actually",
        "Just",
        "Hi",
        "Hello",
        "Hey",
        "Alright",
        "All",
        "Who",
        "What",
        "Why",
        "How",
        "Where",
        "Which",
        "Can",
        "Could",
        "Would",
        "Should",
        "Will",
        "Do",
        "Does",
        "Did",
        "Is",
        "Are",
        "Was",
        "Were",
        "Has",
        "Have",
        "Had",
        "Oh",
        "Um",
        "Uh",
        "Here",
        "There",
        "Not",
        "Nothing",
        "Every",
        "Each",
        "One",
        "Two",
        "Three",
        "Team",
        "Guys",
        "Folks",
        "Anyway",
        "Finally",
        "Also",
        "Because",
        "Since",
        "Until",
        "Once",
        "Sorry",
        "Hmm",
        "Mm",
        "Fine",
        "Cool",
        "Perfect",
        "Exactly",
        "True",
        "Remember",
        "Note",
        "Another",
        "Other",
        "Agenda",
        "Item",
        "Action",
        "Todo",
        "Homework",
        "Assignment",
        "Question",
        "Ok",
        "Okay",
        "Students",
        "Class",
        "Professor",
        "Doctor",
        "Mr",
        "Mrs",
        "Ms",
        "Dr",
        "Я",
        "Мы",
        "Вы",
        "Ты",
        "Он",
        "Она",
        "Они",
        "Оно",
        "Это",
        "Эта",
        "Этот",
        "Эти",
        "Так",
        "Ну",
        "Да",
        "Нет",
        "Хорошо",
        "Окей",
        "Итак",
        "Давайте",
        "Давай",
        "Тогда",
        "Потом",
        "Сегодня",
        "Завтра",
        "Кто",
        "Что",
        "Все",
        "Всё",
        "Если",
        "Когда",
        "Но",
        "И",
        "А",
        "Также",
        "Ещё",
        "Еще",
        "Спасибо",
        "Привет",
        "Коллеги",
        "Ребята",
        "Значит",
        "Короче",
        "Вот",
        "Слушайте",
        "Понедельник",
        "Вторник",
        "Среда",
        "Четверг",
        "Пятница",
        "Суббота",
        "Воскресенье",
        "Отлично",
        "Ладно",
        "Конечно",
        "Может",
        "Можно",
        "Надо",
        "Нужно",
        "Сначала",
        "Дальше",
        "Теперь",
        "Кстати",
        "Вопрос",
        "Задача",
        "Решение",
        "Домашнее",
        "Студенты",
        "Пожалуйста",
        "Всем",
        "Всех",
        "Мне",
        "Нам",
        "Нас",
        "Вам",
    ]
)
NAME_EN = r"(?P<owner>[A-Z][a-z]+(?:[-'][A-Za-z]+)?(?:\s+(?:and|&)\s+[A-Z][a-z]+)?)"
NAME_RU = r"(?P<owner>[А-ЯЁ][а-яё]+(?:\s+и\s+[А-ЯЁ][а-яё]+)?)"

# ---------------------------------------------------------------------------------------------- deadlines
DAYS_EN = r"monday|tuesday|wednesday|thursday|friday|saturday|sunday"
MONTHS_EN = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?"
    r"|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
ORD = r"\d{1,2}(?:st|nd|rd|th)?"
DUE_EN = re.compile(
    rf"""\b(?P<due>
      (?:(?:by|before|until|no\ later\ than|due|on|for)\s+(?:the\s+)?)?
      (?:end\ of\ (?:the\ )?(?:day|week|month|sprint|quarter|year)
        |tomorrow(?:\ (?:morning|afternoon|evening|night))?|tonight|today|this\ (?:afternoon|evening|week)
        |next\ (?:week|month|class|lecture|meeting|time|{DAYS_EN})
        |(?:this\ )?(?:{DAYS_EN})(?:\ (?:morning|afternoon|evening))?
        |(?:{MONTHS_EN})\.?\ {ORD}|(?:the\ )?{ORD}\ (?:of\ )?(?:{MONTHS_EN})|the\ {ORD}
        |eod|eow|noon|\d{{1,2}}(?::\d{{2}})?\ ?(?:am|pm|o'clock))
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)
DAYS_RU = r"понедельник\w*|вторник\w*|сред[уаы]|четверг\w*|пятниц\w*|суббот\w*|воскресень\w*"
MONTHS_RU = (
    r"январ\w*|феврал\w*|март\w*|апрел\w*|ма[яе]|июн\w*|июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*"
)
DUE_RU = re.compile(
    rf"""(?<![\w])(?P<due>
      (?:к|до)\s+(?:{DAYS_RU}|завтра\w*|утра|вечера|концу\s+(?:дня|недели|месяца)|конца\s+(?:дня|недели|месяца)
         |следующ\w+\s+\w+|\d{{1,2}}(?:-?го)?\s+(?:{MONTHS_RU})|\d{{1,2}}(?:-?го)?)
      |послезавтра|завтра(?:\s+утром|\s+вечером)?|сегодня(?:\s+вечером)?|на\s+следующей\s+неделе
      |в\s+(?:понедельник|вторник|среду|четверг|пятницу|субботу|воскресенье)
    )(?![\w])""",
    re.IGNORECASE | re.VERBOSE,
)

# ---------------------------------------------------------------------------------------------- actions
DELIVER_EN = (
    r"send|email|e-mail|write|prepare|update|fix|call|check|review|book|draft|finish|submit|set up|setup|schedule|"
    r"create|order|upload|share|organi[sz]e|follow up|look into|investigate|ask|contact|reach out|make|put together|"
    r"collect|test|deploy|merge|publish|post|print|buy|pay|invoice|translate|record|clean up|confirm|reserve|"
    r"talk to|meet with|move|change|add|remove|get|find|compare|estimate|plan|present|read|solve|complete|bring|"
    r"watch|study|practi[sc]e|revise|document|announce|install|configure|run|analy[sz]e|report|summari[sz]e|"
    r"sign|approve|renew|cancel|hire|interview|onboard|train|design|build|ship|launch|release|write up|loop in"
)
WEAK_EN = re.compile(
    r"^(?:be|been|know|think|like|love|feel|probably|maybe|also be|have been|see|say|tell you|admit|pass|"
    r"keep it short|try|guess|bet|assume|go ahead and share my screen|share my screen|start|stop|repeat|explain|"
    r"show you|give you|remember|agree|wait|hear|listen|take a look at this slide|leave|join|come)\b",
    re.IGNORECASE,
)
ACTIONS_EN = [
    # explicit labels
    ("label", re.compile(r"\b(?:action item|to-?do|next step)s?\s*(?:is|are|:|-)\s*(?P<task>.+)", re.I)),
    # "Dias, can you send the deck by Friday?"
    ("request", re.compile(rf"\b{NAME_EN}\s*,\s*(?:can|could|would|will) you(?: please)?\s+(?P<task>.+)")),
    ("request", re.compile(rf"\b{NAME_EN}\s*,\s*(?:please|make sure (?:you|to))\s+(?P<task>.+)")),
    ("request", re.compile(rf"\b(?:can|could|would) you(?: please)?\s+(?P<task>.+?),\s*{NAME_EN}\s*[?.!]?$")),
    # "Could Marat send the deck?" / "Okay Marat, you'll send it" / "Marat said they'd send it"
    ("request", re.compile(rf"\b(?:[Cc]an|[Cc]ould|[Ww]ould|[Ww]ill)\s+{NAME_EN}\s+(?P<task>(?i:{DELIVER_EN})\b.+)")),
    (
        "request",
        re.compile(
            rf"\b{NAME_EN}\s*,\s*you(?:'ll| will| are going to|'re going to| need to| have to| should)\s+(?P<task>.+)"
        ),
    ),
    (
        "assign",
        re.compile(
            rf"\b{NAME_EN}\s+(?:said|says|promised|mentioned|confirmed)\s+(?:that\s+)?(?:she|he|they)"
            rf"(?:'ll|'d| will| would| is going to| are going to)\s+(?P<task>.+)"
        ),
    ),
    # "Aigerim will update the landing page by Friday."
    (
        "assign",
        re.compile(
            rf"\b{NAME_EN}\s+(?:will|'ll|is going to|is gonna|needs to|has to|should|is to|agreed to|volunteered to|"
            rf"offered to|promised to|is taking care of|takes care of|is responsible for|owns)\s+"
            rf"(?!(?:it|that|this)\b)(?P<task>.+)"
        ),
    ),
    ("assign", re.compile(rf"\b(?:let's have|we'll have|ask)\s+{NAME_EN}\s+(?P<task>(?:{DELIVER_EN})\b.+)", re.I)),
    # "I'll send the minutes tonight." Nobody's name is said, so the owner is whoever spoke.
    (
        "self",
        re.compile(
            rf"\b(?:I'll|I will|I'm going to|I am going to|I'm gonna|I need to|I have to|let me|I can)\s+"
            rf"(?P<task>(?:{DELIVER_EN})\b.+)",
            re.I,
        ),
    ),
    (
        "team",
        re.compile(
            rf"\b(?:we need to|we have to|we should|we'll|we will|we must|we're going to|someone needs to|"
            rf"somebody needs to|someone should|let's make sure (?:we|to))\s+(?P<task>(?:{DELIVER_EN})\b.+)",
            re.I,
        ),
    ),
    # lectures: "For next week, read chapter five." / "Your homework is to solve problems 3 to 7."
    (
        "homework",
        re.compile(
            r"\b(?:for (?:next|the next) (?:week|class|lecture|time|seminar)|homework|assignment|before next class|"
            r"for (?:monday|tuesday|wednesday|thursday|friday))\b[^.?!]*?\b(?P<task>(?:read|write|finish|submit|"
            r"complete|prepare|solve|do|watch|review|bring|study|practi[sc]e|revise)\b.+)",
            re.I,
        ),
    ),
]
VERBS_RU = (
    r"подготов|отправ|пришл|присыл|напиш|сдела|провер|обнов|позвон|закаж|заброни|посмотр|собер|состав|соглас|"
    r"запуст|исправ|добав|перешл|организ|узна|займ|созвон|распечата|оплат|выстав|выложи|опубликова|переведи|"
    r"переведу|переведёт|перевест|договор|напомн|разошл|сдай|сдать|сдаст|прочита|прочти|прочт|реш|выуч|скин|"
    r"доделa|доделa|довед|допиш|оформ|зарегистр|забер|купи|куп|встрет|свяж|отвеч|возьм|подел|загруз|посчита|"
    r"сравн|оцен|протестир|выбер|подпиш|соберёт"
)
ACTIONS_RU = [
    ("label", re.compile(r"(?:задача|action item|туду|следующий шаг)\s*[:\-]\s*(?P<task>.+)", re.I)),
    (
        "request",
        re.compile(
            rf"\b{NAME_RU},\s*(?:пожалуйста,?\s*)?(?:можешь|можете|сможешь|сможете|не мог(?:ла|ли)? бы)\s+(?P<task>.+)"
        ),
    ),
    ("request", re.compile(rf"\b{NAME_RU},\s*(?:пожалуйста,?\s*)?(?P<task>(?i:{VERBS_RU})\w*(?:-ка)?\b.+)")),
    (
        "assign",
        re.compile(
            rf"\b{NAME_RU}\s+(?P<task>(?:(?:возьм[её]т на себя|отвечает за|должен|должна|должны|будет)\s+)?"
            rf"(?i:{VERBS_RU})\w*\b.+)"
        ),
    ),
    ("self", re.compile(rf"(?<!\w)[Яя]\s+(?:тогда\s+|сам[ао]?\s+)?(?P<task>(?:{VERBS_RU})\w*\b.+)", re.I)),
    ("self", re.compile(rf"(?<!\w)(?:мне нужно|мне надо|я должен|я должна)\s+(?P<task>(?:{VERBS_RU})\w*\b.+)", re.I)),
    (
        "team",
        re.compile(
            rf"(?<!\w)(?:нам нужно|нам надо|нам необходимо|мы должны|надо бы|нужно|надо|необходимо|давайте)\s+"
            rf"(?P<task>(?:{VERBS_RU})\w*\b.+)",
            re.I,
        ),
    ),
    (
        "homework",
        re.compile(
            r"(?:домашн\w+ задани\w+|домашка|к следующему (?:занятию|уроку|семинару|разу)|задание на дом)"
            r"[^.?!]*?(?P<task>(?:прочита|прочти|напиш|напис|реш|сдела|подготов|сда|выуч|посмотр)\w*\b.+)",
            re.I,
        ),
    ),
]
# after "Action item:": "Marat to send the deck", "Marat: send the deck", "Марат — отправить договор"
LABEL_OWNER_EN = re.compile(rf"^{NAME_EN}\s*(?:[:\-–—]\s*|\s+(?:to|will|should|needs to|is to|has to)\s+)(?P<task>.+)")
LABEL_OWNER_RU = re.compile(rf"^{NAME_RU}\s*(?:[:\-–—]\s*|\s+(?:должен|должна|должны)\s+)(?P<task>.+)")
# Russian past tense ("Марат подготовила слайды"): something already done, not a task
PAST_RU = re.compile(r"^(?:\w+(?:ал|ял|ил|ел|ыл|ул|ёл|ла|ли|ло))\b", re.I)
QUESTION_START = re.compile(
    r"^(?:do you think|should we|shall we|what if|would it make sense|is it worth"
    r"|как думаете|стоит ли|может,? стоит)\b",
    re.I,
)
NEGATIVE = re.compile(
    r"\b(?:won't|will not|wouldn't|don't need to|doesn't need to|no need to|not going to|never mind|"
    r"не будем|не будет|не будут|не сможет|не успеет|не нужно|не надо|не стоит)\b",
    re.I,
)
HYPOTHETICAL = re.compile(r"^(?:if|maybe if|unless|in case|если|может быть,? если)\b", re.I)

# ---------------------------------------------------------------------------------------------- decisions
DECISION = re.compile(
    r"\b(?:we(?:'ve| have)? decided|we decide|the decision is|decision:|we(?:'ve| have)? agreed|it's agreed|"
    r"agreed that|let's go with|we're going with|we are going with|we'll go with|we will go with|"
    r"we(?:'ve| have)? settled on|we settled|final decision|is approved|we approved|we're not going to|"
    r"we are not going to|we've chosen|we chose|we're sticking with|"
    r"решили|договорились|решение такое|решение:|утвердили|остановились на|выбрали|согласовали|"
    r"не будем|принято решение|оставляем|решено)\b",
    re.I,
)
TENTATIVE = re.compile(r"\b(?:should we|did we|have we|if we|maybe we|не решили|ещё не|еще не|пока не)\b", re.I)

# ---------------------------------------------------------------------------------------------- questions
OPEN_Q = re.compile(
    r"\b(?:open question|still unclear|not clear yet|we don't know yet|nobody knows|need to figure out|"
    r"to be decided|tbd|still open|haven't decided|not decided|"
    r"открытый вопрос|непонятно|неясно|пока не знаем|не решили|нужно разобраться|вопрос открыт)\b",
    re.I,
)
TAG_Q = re.compile(
    r"^(?:right|okay|ok|yeah|you know|isn't it|correct|got it|any questions|questions|"
    r"да|ок|понятно|правильно|вопросы|все готовы|всё понятно)\??$",
    re.I,
)
ANSWER = re.compile(r"^(?:yes|yeah|yep|no|nope|sure|i think|probably|definitely|да|нет|конечно|думаю)\b", re.I)

GENERIC = set(
    [
        "going",
        "think",
        "really",
        "people",
        "thing",
        "things",
        "would",
        "could",
        "okay",
        "right",
        "yeah",
        "actually",
        "maybe",
        "today",
        "week",
        "also",
        "need",
        "make",
        "said",
        "know",
        "like",
        "well",
        "just",
        "good",
        "great",
        "time",
        "something",
        "everyone",
        "everybody",
        "anything",
        "someone",
        "point",
        "points",
        "question",
        "questions",
        "minutes",
        "minute",
        "meeting",
        "call",
        "lecture",
        "class",
        "today's",
        "start",
        "started",
        "let's",
        "last",
        "first",
        "next",
        "want",
        "wanted",
        "talk",
        "talking",
        "discuss",
        "discussed",
        "work",
        "working",
        "done",
        "able",
        "also",
        "sure",
        "looks",
        "look",
        "still",
        "another",
        "other",
        "because",
        "next",
        "item",
        "items",
        "action",
        "agenda",
        "thanks",
        "thank",
        "сегодня",
        "завтра",
        "всем",
        "вопрос",
        "вопросы",
        "встреча",
        "встречу",
        "коллеги",
        "давайте",
        "будет",
        "нужно",
        "надо",
        "тоже",
        "также",
        "потому",
        "можно",
        "сейчас",
    ]
)


def _owner(m: re.Match) -> str | None:
    owner = m.groupdict().get("owner")
    if not owner:
        return None
    first = re.split(r"\s+(?:and|&|и)\s+", owner)
    names = [n for n in first if n not in NOT_NAMES]
    if not names or len(names) != len(first):
        return "INVALID"
    return " and ".join(names) if len(names) > 1 else names[0]


def _due(task: str, lang: str) -> tuple[str, str | None]:
    pattern = DUE_RU if lang == "ru" else DUE_EN
    found = list(pattern.finditer(task))
    if not found:
        return task, None
    m = found[-1]
    due = " ".join(m.group("due").split())
    due_clean = re.sub(r"^(?:by|before|until|no later than|due|on|for)\s+(?:the\s+)?", "", due, flags=re.I)
    task = (task[: m.start()] + task[m.end() :]).strip()
    return task, due_clean.lower()


def _clean_task(task: str) -> str:
    task = re.split(r"\s*(?:,\s*(?:and|but|because|so|which|since|or)\b|;|\s+[-–—]\s+)", task, maxsplit=1)[0]
    task = re.sub(r"[?.!,;:\s]+$", "", task)
    task = re.sub(r",?\s*\b(?:please|пожалуйста)\b,?", "", task, flags=re.I)
    task = re.sub(r"^(?:to|also|just|go ahead and|definitely)\s+", "", task, flags=re.I)
    task = re.sub(r"\s+(?:please|as well|too|then|for us|okay|ok|right|пожалуйста|тогда|ладно)$", "", task, flags=re.I)
    task = re.sub(r"[?.!,;:\s]+$", "", task)
    task = tidy(task)
    return task[:160]


def _actions(sents: list[Sentence], lang: str) -> list[dict]:
    patterns = ACTIONS_RU if lang == "ru" else ACTIONS_EN
    out: list[dict] = []
    for s in sents:
        text = tidy(s.text)
        if NEGATIVE.search(text) or HYPOTHETICAL.match(text):
            continue
        for kind, pattern in patterns:
            m = pattern.search(text)
            if not m:
                continue
            owner = _owner(m)
            if owner == "INVALID":
                continue
            task = m.group("task")
            if kind == "team" and (text.endswith("?") or QUESTION_START.match(text) or DECISION.search(text)):
                continue  # "should we...?" is a question and "let's go with that, we'll..." is a decision
            if lang == "ru" and kind in ("assign", "request") and PAST_RU.match(task.strip()):
                continue
            if kind in ("assign", "label") and lang == "en" and WEAK_EN.match(task):
                continue
            if kind in ("request",) and lang == "en" and WEAK_EN.match(task):
                continue
            if kind == "label":
                inner = LABEL_OWNER_EN if lang == "en" else LABEL_OWNER_RU
                m2 = inner.search(task.strip())
                if m2 and _owner(m2) not in (None, "INVALID"):
                    owner, task = _owner(m2), m2.group("task")
            task, due = _due(task, lang)
            if kind == "homework" and owner is None:
                owner = None
            task = _clean_task(task)
            if len(content_words(task)) < 1 or len(task.split()) < 2:
                continue
            item = {"task": task, "owner": owner, "due": due, "at": s.at}
            if any(
                (o["owner"] or "") == (owner or "")
                and overlap(task, o["task"]) >= 0.6
                and overlap(o["task"], task) >= 0.6
                for o in out
            ):
                continue
            out.append(item)
            break
    return out


def _decisions(sents: list[Sentence], taken: set[int]) -> list[dict]:
    out = []
    for s in sents:
        text = tidy(s.text)
        if s.index in taken or not DECISION.search(text) or TENTATIVE.search(text) or text.endswith("?"):
            continue
        if len(content_words(text)) < 2:
            continue
        if any(overlap(text, d["text"]) > 0.7 for d in out):
            continue
        out.append({"text": text[:240], "at": s.at})
    return out


def _questions(sents: list[Sentence], taken: set[int]) -> list[dict]:
    strong, plain = [], []
    for i, s in enumerate(sents):
        text = tidy(s.text)
        if s.index in taken or TAG_Q.match(text):
            continue
        if OPEN_Q.search(text):
            strong.append({"text": text[:240], "at": s.at})
        elif text.endswith("?") and len(text.split()) >= 5:
            following = sents[i + 1 : i + 3]
            if any(ANSWER.match(tidy(f.text)) for f in following):
                continue
            plain.append({"text": text[:240], "at": s.at})
    return (strong + plain)[:5]


def _keywords(sents: list[Sentence], names: set[str], n: int) -> list[str]:
    counts: Counter[str] = Counter()
    shown: dict[str, Counter[str]] = {}
    for s in sents:
        for w in content_words(s.text):
            if w in GENERIC or len(w) < 4 or w.capitalize() in names or w in {x.lower() for x in names}:
                continue
            k = stem(w)
            counts[k] += 1
            shown.setdefault(k, Counter())[w] += 1
    out = []
    for k, c in counts.most_common():
        if c < 2:
            break
        out.append(shown[k].most_common(1)[0][0])
        if len(out) == n:
            break
    return out


def _key_points(sents: list[Sentence], k: int) -> list[Sentence]:
    docs = [{stem(w) for w in content_words(s.text)} for s in sents]
    df: Counter[str] = Counter(w for d in docs for w in d)
    tf: Counter[str] = Counter(stem(w) for s in sents for w in content_words(s.text))
    n = len(sents)
    scored = []
    for s, d in zip(sents, docs, strict=True):
        if len(d) < 3 or s.text.rstrip().endswith("?"):
            continue
        weight = sum(math.log(1 + tf[w]) * math.log(1 + n / df[w]) for w in d) / math.sqrt(len(d))
        length = min(1.0, len(s.text.split()) / 10)
        scored.append((weight * length, s, d))
    scored.sort(key=lambda x: -x[0])
    picked: list[tuple[Sentence, set[str]]] = []
    for _, s, d in scored:
        if any(len(d & pd) / max(1, len(d | pd)) > 0.4 for _, pd in picked):
            continue
        picked.append((s, d))
        if len(picked) == k:
            break
    return sorted((s for s, _ in picked), key=lambda s: s.index)


def _join(items: list[str], lang: str) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + (" и " if lang == "ru" else " and ") + items[-1]


def summarize(segments: list[Segment], duration: float) -> dict:
    sents = sentences(segments)
    full = " ".join(s.text for s in sents)
    lang = language(full)
    if not sents:
        return {
            "title": "Empty recording" if lang == "en" else "Пустая запись",
            "overview": "Nothing was said in this recording." if lang == "en" else "В этой записи ничего не сказано.",
            "key_points": [],
            "action_items": [],
            "decisions": [],
            "questions": [],
            "language": lang,
            "method": "local",
        }
    actions = _actions(sents, lang)
    action_at = {a["at"] for a in actions}
    taken = {s.index for s in sents if s.at in action_at and any(overlap(a["task"], s.text) > 0.6 for a in actions)}
    decisions = _decisions(sents, taken)
    taken |= {s.index for s in sents for d in decisions if d["at"] == s.at and overlap(d["text"], s.text) > 0.8}
    questions = _questions(sents, taken)
    names = {a["owner"] for a in actions if a["owner"]}
    names |= {p for a in actions if a["owner"] for p in a["owner"].split(" and ")}
    k = max(2, min(12, round(duration / 180) + 2))
    points = [{"text": tidy(s.text)[:300], "at": s.at} for s in _key_points(sents, k)]
    topics = _keywords(sents, names, 4)

    minutes = max(1, round(duration / 60))
    if lang == "ru":
        title = _join([t.capitalize() if i == 0 else t for i, t in enumerate(topics[:3])], lang) or "Запись"
        overview = f"Запись на {minutes} мин."
        if topics:
            overview += f" Основные темы: {_join(topics, lang)}."
        overview += f" Задач: {len(actions)}, решений: {len(decisions)}."
    else:
        title = _join([t.capitalize() if i == 0 else t for i, t in enumerate(topics[:3])], lang) or "Recording"
        overview = f"A {minutes}-minute recording."
        if topics:
            overview += f" Main topics: {_join(topics, lang)}."
        parts = []
        parts.append(f"{len(actions)} action item{'s' * (len(actions) != 1)}")
        parts.append(f"{len(decisions)} decision{'s' * (len(decisions) != 1)}")
        overview += f" {_join(parts, lang).capitalize()}."
    return {
        "title": title[:120],
        "overview": overview,
        "key_points": points,
        "action_items": actions,
        "decisions": decisions,
        "questions": questions,
        "language": lang,
        "method": "local",
    }


def as_text(summary: dict) -> str:
    """A plain-text rendering, used by the CLI and tests."""
    lines = [summary["title"], summary["overview"], ""]
    for a in summary["action_items"]:
        lines.append(
            f"- [{clock(a['at'])}] {a['owner'] or '?'}: {a['task']}" + (f" (due {a['due']})" if a["due"] else "")
        )
    return "\n".join(lines)
