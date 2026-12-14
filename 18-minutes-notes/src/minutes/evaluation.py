"""How good are the summaries? Two test sets:

1. Synthetic meetings (English and Russian) made by a generator with known action items, owners, due dates and
   decisions, plus traps that look like tasks but aren't (things already done, things someone won't do, "if we had
   time" ideas, questions), and speech-to-text style noise (no capitals, missing full stops, "um", sentences cut
   across segments). Thousands of variations, so the numbers are stable.
2. Held-out transcripts in eval/heldout/, written by hand after the rules were finished and not used to tune them.
   They are small, so their numbers are noisy; they're reported as they come out.

Every summary item must point at a moment in the transcript where it was said (grounding); that one is a hard 100%.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from .summarize import local
from .summarize.text import content_words, overlap, stem
from .transcribe.base import Segment

HELDOUT = Path(__file__).resolve().parents[2] / "eval" / "heldout"

PEOPLE_EN = ["Aigerim", "Dias", "Marat", "Sofia", "Tom", "Lena", "Arman", "Zhanna", "Kevin", "Priya"]
PEOPLE_RU = ["Айгерим", "Диас", "Марат", "Софья", "Ержан", "Лена", "Арман", "Жанна", "Олег", "Нина"]

# (task as written after "will"/"can you", past tense for traps)
TASKS_EN = [
    ("send the budget draft to finance", "sent the budget draft to finance"),
    ("book the room for the workshop", "booked the room for the workshop"),
    ("update the onboarding guide", "updated the onboarding guide"),
    ("review the pull request for the payment page", "reviewed the pull request for the payment page"),
    ("call the supplier about the delivery delay", "called the supplier about the delivery delay"),
    ("prepare the slides for the board meeting", "prepared the slides for the board meeting"),
    ("collect feedback from the pilot customers", "collected feedback from the pilot customers"),
    ("fix the login bug on Android", "fixed the login bug on Android"),
    ("write the test plan for the release", "wrote the test plan for the release"),
    ("check the contract with the lawyer", "checked the contract with the lawyer"),
    ("draft the newsletter for December", "drafted the newsletter for December"),
    ("migrate the reports to the new dashboard", "migrated the reports to the new dashboard"),
]
DUES_EN = [
    ("by Friday", "friday"),
    ("by Monday", "monday"),
    ("by tomorrow", "tomorrow"),
    ("by the end of the week", "end of the week"),
    ("next Tuesday", "tuesday"),
    ("before March 3", "march 3"),
    ("", None),
    ("", None),
]
ACTION_EN = [
    "{O}, can you {T} {D}?",
    "{O} will {T} {D}.",
    "Action item: {O} to {T} {D}.",
    "{O} is going to {T} {D}.",
    "{O}, please {T} {D}.",
    "Could {O} {T} {D}?",
    "So {O} will {T} {D}, right?",
    "{O} said they'll {T} {D}.",
    "Okay {O}, you'll {T} {D}.",
    "{O} takes care of it: {O} will {T} {D}.",
]
SELF_EN = ["I'll {T} {D}.", "I will {T} {D}.", "Let me {T} {D}."]
TRAPS_EN = [
    "{O} already {P} last week.",
    "If we had more time we could {T}.",
    "{O} won't {T} this sprint.",
    "Do you think we should {T} at some point?",
    "Remember when {O} {P}? That took ages.",
    "Last month {O} {P}, and it went fine.",
]
DECISION_EN = [
    ("We decided to {X}.", True),
    ("Okay, so we're going with this: we {X2}.", True),
    ("The decision is to {X}.", True),
    ("We agreed to {X}.", True),
    ("Let's go with that, we'll {X}.", True),
    ("Should we {X}? Let's talk about it next time.", False),
]
DECISIONS_EN = [
    ("launch the booking page on the first of March", "launch the booking page on the first of March"),
    ("keep the old pricing for existing customers", "keep the old pricing for existing customers"),
    ("move the weekly standup to ten o'clock", "move the weekly standup to ten o'clock"),
    ("use Postgres for the new reporting service", "use Postgres for the new reporting service"),
    ("drop the Kazakh version until the summer", "drop the Kazakh version until the summer"),
    ("hire one more designer in the spring", "hire one more designer in the spring"),
]
TOPICS_EN = {
    "marketing": [
        "The campaign brought in about four hundred new sign ups last month.",
        "Most of the traffic still comes from Instagram and word of mouth.",
        "The landing page converts better on desktop than on phones.",
        "We should look at why people drop off on the pricing page.",
    ],
    "engineering": [
        "The new API is about twice as fast as the old one in our tests.",
        "We still see timeouts when the payment provider is slow.",
        "Most crashes last week came from one old Android version.",
        "The database migration finished without any data loss.",
    ],
    "sales": [
        "Three clinics asked for a demo after the conference.",
        "The biggest objection is still the setup fee.",
        "Clients like the reminders more than anything else in the product.",
        "We lost one deal because they needed an integration we don't have.",
    ],
}
FILLER_EN = ["Okay.", "Right, moving on.", "Thanks everyone.", "Good morning, let's start.", "Any other updates?"]

# Russian: (infinitive, 3rd person future, 1st person future, past)
TASKS_RU = [
    ("отправить черновик бюджета в финансовый отдел", "отправит черновик бюджета в финансовый отдел",
     "отправлю черновик бюджета в финансовый отдел", "отправила черновик бюджета в финансовый отдел"),
    ("забронировать зал для воркшопа", "забронирует зал для воркшопа", "забронирую зал для воркшопа",
     "забронировала зал для воркшопа"),
    ("обновить инструкцию для новых сотрудников", "обновит инструкцию для новых сотрудников",
     "обновлю инструкцию для новых сотрудников", "обновила инструкцию для новых сотрудников"),
    ("позвонить поставщику насчёт задержки", "позвонит поставщику насчёт задержки",
     "позвоню поставщику насчёт задержки", "позвонила поставщику насчёт задержки"),
    ("подготовить слайды для совета директоров", "подготовит слайды для совета директоров",
     "подготовлю слайды для совета директоров", "подготовила слайды для совета директоров"),
    ("собрать отзывы пилотных клиентов", "соберёт отзывы пилотных клиентов", "соберу отзывы пилотных клиентов",
     "собрала отзывы пилотных клиентов"),
    ("исправить ошибку входа на андроиде", "исправит ошибку входа на андроиде", "исправлю ошибку входа на андроиде",
     "исправила ошибку входа на андроиде"),
    ("проверить договор с юристом", "проверит договор с юристом", "проверю договор с юристом",
     "проверила договор с юристом"),
]  # fmt: skip
DUES_RU = [
    ("до пятницы", "пятниц"),
    ("к понедельнику", "понедельник"),
    ("завтра", "завтра"),
    ("до конца недели", "конца недели"),
    ("во вторник", "вторник"),
    ("", None),
    ("", None),
]
ACTION_RU = [
    "{O}, можешь {I} {D}?",
    "{O} {F3} {D}.",
    "Задача: {O} — {I} {D}.",
    "{O}, пожалуйста, {I} {D}.",
    "Значит, {O} {F3} {D}.",
    "{O}, сможешь {I} {D}?",
]
SELF_RU = ["Я {F1} {D}.", "Хорошо, я {F1} {D}."]
TRAPS_RU = [
    "{O} уже {P} на прошлой неделе.",
    "Если бы было время, мы могли бы {I}.",
    "{O} не будет {I} в этом спринте.",
    "Как думаете, стоит ли {I}?",
]
DECISION_RU = [
    ("Мы решили {X}.", True),
    ("Договорились {X}.", True),
    ("Решено: {X}.", True),
    ("Может, стоит {X}? Обсудим в следующий раз.", False),
]
DECISIONS_RU = [
    "запустить страницу записи первого марта",
    "оставить старые цены для текущих клиентов",
    "перенести планёрку на десять утра",
    "использовать Postgres для нового сервиса отчётов",
    "отложить казахскую версию до лета",
]
TOPICS_RU = {
    "маркетинг": [
        "Кампания принесла около четырёхсот новых регистраций в прошлом месяце.",
        "Большая часть трафика всё ещё приходит из инстаграма и по рекомендациям.",
        "Лендинг лучше конвертирует на компьютерах, чем на телефонах.",
    ],
    "разработка": [
        "Новый сервис примерно в два раза быстрее старого.",
        "Таймауты всё ещё бывают, когда платёжный провайдер тормозит.",
        "Миграция базы прошла без потери данных.",
    ],
    "продажи": [
        "Три клиники попросили демо после конференции.",
        "Главное возражение по-прежнему стоимость подключения.",
        "Клиентам больше всего нравятся напоминания.",
    ],
}
FILLER_RU = ["Так.", "Хорошо, дальше.", "Всем спасибо.", "Доброе утро, начинаем.", "Есть ещё что-то?"]


@dataclass
class Meeting:
    segments: list[Segment]
    duration: float
    language: str
    actions: list[dict] = field(default_factory=list)  # {task, owner, due, at}
    decisions: list[dict] = field(default_factory=list)  # {text, at}
    traps: int = 0
    name: str = ""


def _noisy(text: str, rng: random.Random, lang: str, noise: float) -> str:
    """Make a sentence look like raw speech-to-text output."""
    if rng.random() < noise * 0.5:
        text = (rng.choice(["um, ", "uh, ", "so, "]) if lang == "en" else rng.choice(["ну, ", "вот, ", "э, "])) + (
            text[0].lower() + text[1:]
        )
    if rng.random() < noise * 0.6:
        text = text.rstrip(".")
    if rng.random() < noise * 0.3:
        text = text.lower()
    return text


def generate(seed: int, language: str = "en", noise: float = 0.3) -> Meeting:
    rng = random.Random(seed)
    en = language == "en"
    people = rng.sample(PEOPLE_EN if en else PEOPLE_RU, 4)
    topics = TOPICS_EN if en else TOPICS_RU
    lines: list[tuple[str, dict | None]] = [(rng.choice(FILLER_EN if en else FILLER_RU), None)]
    tasks = rng.sample(TASKS_EN if en else TASKS_RU, 6)
    n_actions, n_traps = rng.randint(2, 4), rng.randint(1, 3)
    for topic in rng.sample(list(topics), 2):
        for sentence in rng.sample(topics[topic], 2):
            lines.append((sentence, None))
    plans: list[tuple[str, dict | None]] = []
    for task in tasks[:n_actions]:
        owner = rng.choice(people)
        due_text, due_key = rng.choice(DUES_EN if en else DUES_RU)
        if rng.random() < 0.15:
            tmpl, gold_owner = rng.choice(SELF_EN if en else SELF_RU), None
        else:
            tmpl, gold_owner = rng.choice(ACTION_EN if en else ACTION_RU), owner
        if en:
            text = tmpl.format(O=owner, T=task[0], D=due_text)
            gold_task = task[0]
        else:
            text = tmpl.format(O=owner, I=task[0], F3=task[1], F1=task[2], D=due_text)
            gold_task = task[0]
        text = " ".join(text.split()).replace(" ?", "?").replace(" .", ".")
        plans.append((text, {"kind": "action", "task": gold_task, "owner": gold_owner, "due": due_key}))
    for task in tasks[n_actions : n_actions + n_traps]:
        owner = rng.choice(people)
        tmpl = rng.choice(TRAPS_EN if en else TRAPS_RU)
        text = tmpl.format(O=owner, T=task[0], P=task[1]) if en else tmpl.format(O=owner, I=task[0], P=task[3])
        plans.append((text, {"kind": "trap"}))
    for _ in range(rng.randint(1, 2)):
        if en:
            tmpl, real = rng.choice(DECISION_EN)
            x, x2 = rng.choice(DECISIONS_EN)
            text = tmpl.format(X=x, X2=x2)
        else:
            tmpl, real = rng.choice(DECISION_RU)
            x = rng.choice(DECISIONS_RU)
            text = tmpl.format(X=x)
        plans.append((text, {"kind": "decision", "text": x} if real else {"kind": "trap"}))
    rng.shuffle(plans)
    body = lines[1:] + plans
    rng.shuffle(body)
    lines = [lines[0], *body, (rng.choice(FILLER_EN if en else FILLER_RU), None)]

    segments: list[Segment] = []
    meeting = Meeting([], 0.0, language)
    t = 0.0
    for text, gold in lines:
        text = _noisy(text, rng, language, noise)
        words = text.split()
        length = max(1.0, len(words) * rng.uniform(0.32, 0.45))
        if gold:
            if gold["kind"] == "action":
                meeting.actions.append({**gold, "at": t})
            elif gold["kind"] == "decision":
                meeting.decisions.append({"text": gold["text"], "at": t})
            else:
                meeting.traps += 1
        if len(words) > 8 and rng.random() < noise:  # speech-to-text often cuts a sentence across two segments
            cut = rng.randint(3, len(words) - 3)
            half = length * cut / len(words)
            segments.append(Segment(t, t + half, " ".join(words[:cut])))
            segments.append(Segment(t + half, t + length, " ".join(words[cut:])))
        else:
            segments.append(Segment(t, t + length, text))
        t += length + rng.uniform(0.2, 1.5)
    meeting.segments = segments
    meeting.duration = t
    meeting.name = f"synthetic-{language}-{seed}"
    return meeting


# ---------------------------------------------------------------- scoring


def _same_owner(gold: str | None, got: str | None) -> bool:
    if gold is None:
        return True  # "I'll do it": the speaker isn't known in a transcript without speaker labels
    return bool(got) and gold.lower() in got.lower()


def _same_due(gold: str | None, got: str | None) -> bool:
    if gold is None:
        return got is None
    if not got:
        return False
    return {stem(w) for w in content_words(gold)} <= {stem(w) for w in content_words(got)} or gold in got.lower()


def _match(gold: list[dict], got: list[dict], key: str, window: float = 20.0) -> list[tuple[dict, dict]]:
    pairs, used = [], set()
    for g in gold:
        best, best_score = None, 0.5
        for i, p in enumerate(got):
            if i in used or abs(p["at"] - g["at"]) > window:
                continue
            score = overlap(g[key], p[key])
            if score >= best_score:
                best, best_score = i, score
        if best is not None:
            used.add(best)
            pairs.append((g, got[best]))
    return pairs


def grounded(item: dict, text_key: str, segments: list[Segment]) -> bool:
    """The item's time points at the segment(s) where its words were said."""
    near = " ".join(s.text for s in segments if s.end >= item["at"] - 1 and s.start <= item["at"] + 40)
    return overlap(item[text_key], near) >= 0.6


@dataclass
class Score:
    gold_actions: int = 0
    found_actions: int = 0
    matched_actions: int = 0
    owner_ok: int = 0
    owner_total: int = 0
    due_ok: int = 0
    gold_decisions: int = 0
    found_decisions: int = 0
    matched_decisions: int = 0
    items: int = 0
    grounded: int = 0
    meetings: int = 0
    traps: int = 0
    misses: list[str] = field(default_factory=list)
    extras: list[str] = field(default_factory=list)

    def add(self, gold_actions, gold_decisions, segments, duration, traps=0, name=""):
        summary = local.summarize(segments, duration)
        self.meetings += 1
        self.traps += traps
        got_a, got_d = summary["action_items"], summary["decisions"]
        pairs = _match(gold_actions, got_a, "task")
        self.gold_actions += len(gold_actions)
        self.found_actions += len(got_a)
        self.matched_actions += len(pairs)
        for g, p in pairs:
            if g.get("owner"):
                self.owner_total += 1
                self.owner_ok += _same_owner(g["owner"], p["owner"])
            self.due_ok += _same_due(g.get("due"), p["due"])
        matched_gold = [id(g) for g, _ in pairs]
        matched_got = [id(p) for _, p in pairs]
        if len(self.misses) < 40:
            self.misses += [f"{name}: {g['task']}" for g in gold_actions if id(g) not in matched_gold]
        if len(self.extras) < 40:
            self.extras += [f"{name}: {p['task']}" for p in got_a if id(p) not in matched_got]
        dpairs = _match(gold_decisions, got_d, "text")
        self.gold_decisions += len(gold_decisions)
        self.found_decisions += len(got_d)
        self.matched_decisions += len(dpairs)
        for key, items in (("task", got_a), ("text", got_d), ("text", summary["key_points"])):
            for it in items:
                self.items += 1
                self.grounded += grounded(it, key, segments)
        for q in summary["questions"]:
            self.items += 1
            self.grounded += grounded(q, "text", segments)
        return summary

    def result(self) -> dict:
        def ratio(a, b):
            return round(a / b, 3) if b else None

        return {
            "meetings": self.meetings,
            "gold_action_items": self.gold_actions,
            "action_recall": ratio(self.matched_actions, self.gold_actions),
            "action_precision": ratio(self.matched_actions, self.found_actions),
            "owner_accuracy": ratio(self.owner_ok, self.owner_total),
            "due_accuracy": ratio(self.due_ok, self.matched_actions),
            "decision_recall": ratio(self.matched_decisions, self.gold_decisions),
            "decision_precision": ratio(self.matched_decisions, self.found_decisions),
            "grounded": ratio(self.grounded, self.items),
            "traps": self.traps,
            "example_misses": self.misses[:8],
            "example_extras": self.extras[:8],
        }


def load_heldout(folder: Path = HELDOUT) -> list[dict]:
    out = []
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text())
        data["name"] = path.stem
        out.append(data)
    return out


def heldout_meeting(data: dict) -> tuple[list[Segment], float, list[dict], list[dict]]:
    """Held-out files give lines with times; gold items name the line they were said in."""
    segments = [Segment(float(a), float(b), t) for a, b, t in data["lines"]]
    duration = segments[-1].end if segments else 0.0
    actions = [
        {"task": a["task"], "owner": a.get("owner"), "due": a.get("due"), "at": segments[a["line"]].start}
        for a in data.get("actions", [])
    ]
    decisions = [{"text": d["text"], "at": segments[d["line"]].start} for d in data.get("decisions", [])]
    return segments, duration, actions, decisions


def run(n: int = 400, seed: int = 18) -> dict:
    result: dict = {"synthetic": {}, "heldout": {}}
    for lang in ("en", "ru"):
        score = Score()
        for i in range(n):
            m = generate(seed * 100_000 + i, lang)
            score.add(m.actions, m.decisions, m.segments, m.duration, m.traps, m.name)
        result["synthetic"][lang] = score.result()
    clean = Score()
    for i in range(n // 4):
        m = generate(seed * 100_000 + 50_000 + i, "en", noise=0.0)
        clean.add(m.actions, m.decisions, m.segments, m.duration, m.traps, m.name)
    result["synthetic"]["en_no_noise"] = clean.result()
    for lang in ("en", "ru"):
        score = Score()
        for data in load_heldout():
            if data.get("language", "en") != lang:
                continue
            segments, duration, actions, decisions = heldout_meeting(data)
            score.add(actions, decisions, segments, duration, 0, data["name"])
        if score.meetings:
            result["heldout"][lang] = score.result()
    return result


GATES = {
    # synthetic, per language: set before the first full run, from what a person would accept in a product
    "action_recall": 0.80,
    "action_precision": 0.80,
    "owner_accuracy": 0.85,
    "due_accuracy": 0.80,
    "decision_recall": 0.70,
    "grounded": 1.0,
}


def failures(result: dict) -> list[str]:
    bad = []
    for lang in ("en", "ru"):
        r = result["synthetic"][lang]
        for key, floor in GATES.items():
            if r[key] is None or r[key] < floor:
                bad.append(f"synthetic {lang} {key} {r[key]} < {floor}")
    for lang, r in result["heldout"].items():
        if r["grounded"] is not None and r["grounded"] < 1.0:
            bad.append(f"held-out {lang} grounded {r['grounded']} < 1.0")
    return bad
