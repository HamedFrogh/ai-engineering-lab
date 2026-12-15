"""Does the clip picker find the good parts? A benchmark on generated talks with known highlights.

Each talk mixes "highlight" stretches (a strong opening, a concrete story or tip, a clear takeaway) with "ramble"
stretches (filler, back-references, long pauses, vague talk). Some rambles contain hook-like words on purpose, so a
picker that only looks for words like "best" or "secret" is punished. We measure how many picked clips land on a
highlight and how many highlights get found, against two baselines: random windows and evenly spaced windows.

This checks that the picker does what it was designed to do. It does not show that clips will go viral: only
posting real clips and reading the numbers can show that.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

from .highlights import Candidate, how_many, pick
from .transcript import Word

BANK = {
    "en": {
        "hook": [
            "Why do most beginners stop going to the gym after three weeks?",
            "Here's the mistake that cost me two years of progress.",
            "Nobody tells you this about learning a language as an adult.",
            "Do you know the one habit every top student I taught had in common?",
            "Stop writing your essays the night before, and here's why.",
            "What if the problem isn't your diet at all?",
            "The truth is, motivation never shows up first.",
            "Have you ever wondered why your videos get no views?",
            "Most people price their services completely wrong.",
            "I was wrong about cardio for ten years.",
        ],
        "body": [
            "When I was nineteen I trained six days a week and gained nothing, because I never slept more than five hours.",
            "I remember my first client in Almaty, she wanted to lose eight kilos before her wedding in March.",
            "One day a student showed me his notebook, and every page had exactly three new words with one example each.",
            "Last year I tested posting every day for sixty days, and the short clips brought four times more followers.",
            "We tracked forty students for a full semester and the ones who reviewed for ten minutes daily scored twenty points higher.",
            "My first business sold handmade notebooks, and I priced them below cost for almost a year.",
            "I decided to cut sugar for thirty days, and the first week was honestly terrible.",
            "Years ago a coach told me to film every set, and watching my squat on video changed everything.",
            "A podcast guest of mine doubled her bookings by answering every comment within one hour.",
            "I realized the reading section isn't about vocabulary, it's about finding the sentence that answers the question.",
            "Our team cut meetings from five a week to one, and shipped the app two months early.",
            "I used to skip warmups, then a shoulder injury kept me out of training for four months.",
        ],
        "detail": [
            "Write the target on paper, put it on the fridge, and check it every single morning.",
            "Start with fifteen minutes, three times a week, and add five minutes every second week.",
            "Record yourself once, watch it at double speed, and fix only the biggest problem.",
            "Use a timer, twenty five minutes of work, then five minutes away from the screen.",
            "Pick one platform, post at the same hour, and reply to every comment for a month.",
            "Sleep is the cheapest performance booster there is, and almost nobody protects it.",
            "Charge for the result you deliver, not the hours you spend, and say the price out loud.",
            "Read the question first, then scan the paragraph for the names, numbers and dates it mentions.",
        ],
        "payoff": [
            "That's why consistency beats intensity every time.",
            "The lesson is simple: protect your sleep before you add anything else.",
            "So the answer is to measure one thing and ignore the rest.",
            "Bottom line, small daily reps win over heroic weekends.",
            "What I learned is that the price tells people how seriously to take you.",
            "Remember this: the first version only has to exist, not be perfect.",
            "The key is to make the habit so small you can't say no to it.",
            "And that's how a boring routine became my biggest advantage.",
        ],
        "ramble": [
            "So yeah, um, like I said before, it's kind of, you know, whatever works.",
            "And, uh, that thing we talked about, it was, I mean, sort of like that.",
            "Okay so, um, where was I, yeah, so basically that, you know.",
            "And then, like, it was kind of the best, I mean, it was fine I guess.",
            "But yeah, so, um, anyway, that's, that's sort of the thing with it.",
            "Which, uh, I mean, you know, it depends, it really kind of depends.",
            "So, hmm, let me just check the chat, okay, yeah, I see some people.",
            "It's like, um, the secret, I mean, not really a secret, just, you know.",
            "And, yeah, so we'll get back to that later, um, maybe, we'll see.",
            "Right, so, uh, can everyone hear me, okay, okay, good, so yeah.",
            "That was, um, kind of what happened, sort of, and then, yeah.",
            "Because, like, you know, it's basically the same as the other one.",
            "So, um, I think that's it for this part, uh, let me see the next slide.",
            "Well, I mean, people say all sorts of things, you know, so, yeah.",
        ],
    },
    "ru": {
        "hook": [
            "Почему большинство новичков бросают зал через три недели?",
            "Вот ошибка, которая стоила мне двух лет прогресса.",
            "Никто не говорит вам этого про изучение языка во взрослом возрасте.",
            "Знаете ли вы главную привычку всех моих лучших студентов?",
            "Перестаньте писать эссе в последнюю ночь, и вот почему.",
            "Что если проблема вовсе не в вашей диете?",
            "Правда в том, что мотивация никогда не приходит первой.",
            "Большинство людей неправильно ставят цену на свои услуги.",
            "Я ошибался насчет кардио десять лет.",
        ],
        "body": [
            "Когда я был студентом, я тренировался шесть дней в неделю и не рос, потому что спал по пять часов.",
            "Я помню свою первую клиентку в Алматы, она хотела сбросить восемь килограммов к свадьбе в марте.",
            "Однажды студент показал мне тетрадь, где на каждой странице было ровно три новых слова с примером.",
            "В прошлом году я выкладывал короткие видео шестьдесят дней подряд, и подписчиков стало в четыре раза больше.",
            "Мой первый бизнес продавал блокноты ручной работы, и почти год я продавал их дешевле себестоимости.",
            "Я решила убрать сахар на тридцать дней, и первая неделя была ужасной.",
            "Много лет назад тренер сказал снимать каждый подход, и видео моего приседа изменило все.",
            "Раньше я пропускал разминку, а потом травма плеча выбила меня из тренировок на четыре месяца.",
            "Наша команда сократила встречи с пяти в неделю до одной и выпустила приложение на два месяца раньше.",
        ],
        "detail": [
            "Напишите цель на бумаге, повесьте на холодильник и проверяйте ее каждое утро.",
            "Начните с пятнадцати минут три раза в неделю и добавляйте пять минут каждые две недели.",
            "Запишите себя один раз, посмотрите на двойной скорости и исправьте только главную проблему.",
            "Ставьте таймер: двадцать пять минут работы, потом пять минут без экрана.",
            "Берите деньги за результат, а не за часы, и называйте цену вслух.",
            "Сон самый дешевый способ стать сильнее, и почти никто его не бережет.",
        ],
        "payoff": [
            "Вот почему регулярность всегда побеждает интенсивность.",
            "Главный урок простой: сначала защитите сон, а потом добавляйте остальное.",
            "В итоге маленькие ежедневные шаги сильнее героических выходных.",
            "Что я понял: цена показывает людям, насколько серьезно к вам относиться.",
            "Запомните: первая версия должна просто существовать, а не быть идеальной.",
            "Ключ в том, чтобы привычка была настолько маленькой, что от нее нельзя отказаться.",
        ],
        "ramble": [
            "Ну вот, как бы, как я уже говорил, это типа, в общем, кому как.",
            "И, ээ, то, о чем мы говорили, это было, ну, как бы так.",
            "Так, ну, о чем я, да, короче, вот это вот.",
            "А потом, типа, было как бы лучше всего, ну, нормально, в общем.",
            "Но да, ну, короче, это, это вот такая история с этим.",
            "Что, ээ, то есть, ну, зависит, это реально как бы зависит.",
            "Так, мм, сейчас посмотрю чат, так, да, вижу людей.",
            "Это типа секрет, ну, не секрет, просто, в общем, вот.",
            "Ладно, так, ээ, всем слышно, хорошо, хорошо, ну вот.",
            "Потому что, как бы, в общем, это то же самое, что и другое.",
        ],
    },
}


@dataclass
class Talk:
    words: list[Word]
    gold: list[tuple[float, float]]  # the highlight stretches
    duration: float


def _say(words: list[Word], text: str, t: float, rng: random.Random, wps: float) -> float:
    for tok in text.split():
        d = max(0.12, len(tok) * 0.055 + rng.uniform(-0.03, 0.05))
        words.append(Word(round(t, 3), round(t + d, 3), tok))
        t += max(d + 0.04, 1 / wps + rng.uniform(-0.06, 0.08))
    return t


def build_talk(rng: random.Random, lang: str, segments: int = 14, highlights: int = 4) -> Talk:
    bank = BANK[lang]
    kinds = ["highlight"] * highlights + ["ramble"] * (segments - highlights)
    rng.shuffle(kinds)
    words: list[Word] = []
    gold: list[tuple[float, float]] = []
    t = 0.5
    for kind in kinds:
        start = t
        if kind == "highlight":
            parts = [rng.choice(bank["hook"]), rng.choice(bank["body"])]
            parts += rng.sample(bank["detail"], rng.randint(1, 2))
            parts.append(rng.choice(bank["payoff"]))
            for p in parts:
                t = _say(words, p, t, rng, wps=rng.uniform(2.6, 3.2)) + rng.uniform(0.25, 0.5)
            gold.append((start, words[-1].end))
        else:
            for p in rng.sample(bank["ramble"], rng.randint(4, 6)):
                t = _say(words, p, t, rng, wps=rng.uniform(1.8, 2.6)) + rng.uniform(0.6, 1.6)
        t += rng.uniform(0.3, 0.8)
    return Talk(words, gold, t)


def _hit(c: tuple[float, float], gold: list[tuple[float, float]]) -> bool:
    """A clip counts when at least 60% of it lies inside one highlight."""
    length = c[1] - c[0]
    return any(max(0.0, min(c[1], g[1]) - max(c[0], g[0])) >= 0.6 * length for g in gold)


def _found(gold: tuple[float, float], clips: list[tuple[float, float]]) -> bool:
    """A highlight counts as found when one clip covers at least half of it."""
    length = gold[1] - gold[0]
    return any(max(0.0, min(c[1], gold[1]) - max(c[0], gold[0])) >= 0.5 * length for c in clips)


def _random_windows(rng: random.Random, talk: Talk, n: int) -> list[tuple[float, float]]:
    out = []
    for _ in range(n):
        d = rng.uniform(25, 45)
        s = rng.uniform(0, max(0.1, talk.duration - d))
        out.append((s, s + d))
    return out


def _even_windows(talk: Talk, n: int) -> list[tuple[float, float]]:
    step = talk.duration / n
    return [(k * step + step / 2 - 17.5, k * step + step / 2 + 17.5) for k in range(n)]


def run(talks: int = 200, seed: int = 7) -> dict:
    rng = random.Random(seed)
    result: dict = {"talks_per_language": talks, "languages": {}}
    for lang in BANK:
        rows = {"picker": [], "no_word_lists": [], "random": [], "even": []}
        found = {"picker": [], "no_word_lists": [], "random": [], "even": []}
        top1, lengths, standalone = [], [], []
        for _ in range(talks):
            talk = build_talk(rng, lang, segments=rng.randint(10, 18), highlights=rng.randint(3, 5))
            n = len(talk.gold)
            picked: list[Candidate] = pick(talk.words, n, language=lang)
            spans = {
                "picker": [(c.start, c.end) for c in picked],
                # the same picker with no language word lists (what Persian or Kazakh videos get)
                "no_word_lists": [(c.start, c.end) for c in pick(talk.words, n, language="fa")],
                "random": _random_windows(rng, talk, n),
                "even": _even_windows(talk, n),
            }
            for name, clips in spans.items():
                rows[name].append(sum(_hit(c, talk.gold) for c in clips) / max(1, len(clips)))
                found[name].append(sum(_found(g, clips) for g in talk.gold) / n)
            top1.append(1.0 if picked and _hit((picked[0].start, picked[0].end), talk.gold) else 0.0)
            lengths += [c.duration for c in picked]
            standalone += [c.parts.get("standalone", 0.0) for c in picked]
        result["languages"][lang] = {
            "precision": {k: round(statistics.mean(v), 3) for k, v in rows.items()},
            "recall": {k: round(statistics.mean(v), 3) for k, v in found.items()},
            "top1_precision": round(statistics.mean(top1), 3),
            "clip_seconds_median": round(statistics.median(lengths), 1),
            "clip_seconds_range": [round(min(lengths), 1), round(max(lengths), 1)],
            "starts_cleanly": round(statistics.mean(standalone), 3),
        }
    result["clips_for_a_30_minute_video"] = how_many(1800)
    return result


GATES = {
    "precision": 0.80,  # picked clips that land on a highlight
    "recall": 0.75,  # highlights found
    "top1_precision": 0.85,
    "lift_over_random": 2.5,  # picker precision divided by random-window precision
}


def failures(result: dict) -> list[str]:
    bad = []
    for lang, r in result["languages"].items():
        p, rc = r["precision"], r["recall"]
        if p["picker"] < GATES["precision"]:
            bad.append(f"{lang}: precision {p['picker']} < {GATES['precision']}")
        if rc["picker"] < GATES["recall"]:
            bad.append(f"{lang}: recall {rc['picker']} < {GATES['recall']}")
        if r["top1_precision"] < GATES["top1_precision"]:
            bad.append(f"{lang}: best clip on a highlight {r['top1_precision']} < {GATES['top1_precision']}")
        lift = p["picker"] / max(0.01, p["random"])
        if lift < GATES["lift_over_random"]:
            bad.append(f"{lang}: only {lift:.1f}x better than random windows (< {GATES['lift_over_random']}x)")
        lo, hi = r["clip_seconds_range"]
        if lo < 15 - 0.01 or hi > 60 + 0.01:
            bad.append(f"{lang}: clip lengths {lo}-{hi} s outside 15-60 s")
    return bad


def markdown(result: dict) -> str:
    lines = [
        "# Clip picking benchmark",
        "",
        f"{result['talks_per_language']} generated talks per language, each with 3 to 5 known highlights hidden among "
        "rambling stretches (some rambles contain hook words on purpose).",
        "",
        "| Language | Picked clips on a highlight | Highlights found | Best clip on a highlight | Without word lists | "
        "Random windows | Evenly spaced | Median clip |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for lang, r in result["languages"].items():
        p, rc = r["precision"], r["recall"]
        lines.append(
            f"| {lang} | {p['picker']:.0%} | {rc['picker']:.0%} | {r['top1_precision']:.0%} | "
            f"{p['no_word_lists']:.0%} / {rc['no_word_lists']:.0%} | {p['random']:.0%} / {rc['random']:.0%} | {p['even']:.0%} / {rc['even']:.0%} | "
            f"{r['clip_seconds_median']} s |"
        )
    lines += [
        "",
        'The last three columns show clips on a highlight / highlights found. "Without word lists" is the same picker '
        "using only questions, numbers, pace, pauses, distinct words and length, which is what videos in languages "
        "without word lists (Persian, Kazakh) get.",
        "",
    ]
    bad = failures(result)
    lines.append("All gates pass." if not bad else "Gates failed:\n" + "\n".join(f"- {b}" for b in bad))
    return "\n".join(lines) + "\n"
