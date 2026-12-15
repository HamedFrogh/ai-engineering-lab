"""Picking the moments worth posting.

A good short clip opens with a hook (a question, a bold claim, a number, a "you"), makes sense on its own (it doesn't
start with "and so that's why..."), keeps talking (no dead air, few "um"s), says something specific to this video
rather than small talk, and ends on a complete thought, ideally a takeaway. Each candidate window of whole sentences
is scored on these signals; the best ones that don't overlap are kept, each with the reasons it was picked.

This runs with no AI and no cost. An optional AI pass (ai.py) can re-rank the shortlist and write titles.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .transcript import Sentence, Word, language_of, sentences

TOKEN = re.compile(r"[\w'’-]+", re.UNICODE)

LEX = {
    "en": {
        "hook": {
            "secret",
            "mistake",
            "mistakes",
            "truth",
            "never",
            "stop",
            "nobody",
            "everyone",
            "biggest",
            "worst",
            "best",
            "why",
            "how",
            "wrong",
            "myth",
            "actually",
            "surprising",
            "shocking",
            "warning",
            "problem",
            "lie",
            "lies",
            "hate",
            "love",
            "crazy",
            "insane",
            "simple",
            "trick",
            "rule",
            "rules",
            "habit",
            "habits",
            "fastest",
            "easiest",
            "hardest",
            "only",
            "real",
            "reason",
            "changed",
            "regret",
            "fail",
            "failed",
            "quit",
            "money",
        },
        "hook_phrases": [
            "most people",
            "here's why",
            "here is why",
            "the reason",
            "nobody tells",
            "no one tells",
            "what if",
            "let me tell",
            "the one thing",
            "the number one",
            "you need to",
            "you have to",
            "if you",
            "do you",
            "have you",
            "did you know",
            "you won't",
            "the truth is",
            "stop doing",
            "the problem is",
            "i was wrong",
        ],
        "payoff": [
            "that's why",
            "that is why",
            "the lesson",
            "the key",
            "the point is",
            "remember",
            "so the answer",
            "bottom line",
            "what i learned",
            "the takeaway",
            "in short",
            "the secret is",
            "here's the thing",
            "that's how",
            "that changed",
            "and that's",
            "the trick is",
            "the answer is",
            "what works",
        ],
        "story": [
            "when i was",
            "i remember",
            "one day",
            "last year",
            "years ago",
            "the first time",
            "i used to",
            "my first",
            "i decided",
            "i realized",
            "i learned",
            "true story",
            "back then",
            "i had",
        ],
        "energy": {
            "really",
            "huge",
            "massive",
            "incredible",
            "amazing",
            "terrible",
            "absolutely",
            "completely",
            "literally",
            "seriously",
            "dramatically",
            "every",
            "always",
            "guaranteed",
            "instantly",
            "powerful",
        },
        "filler": {"um", "uh", "erm", "hmm", "mm", "like", "basically", "kinda", "sorta", "okay", "ok", "yeah"},
        "filler_phrases": ["you know", "i mean", "sort of", "kind of"],
        "back": {
            "and",
            "but",
            "so",
            "because",
            "which",
            "that",
            "it",
            "this",
            "those",
            "these",
            "he",
            "she",
            "they",
            "also",
            "then",
            "anyway",
            "or",
            "plus",
            "yeah",
            "right",
            "exactly",
            "well",
        },
        "you": {"you", "your", "you're", "yourself", "you've", "you'll"},
        "stop": {
            "the",
            "a",
            "an",
            "and",
            "or",
            "but",
            "so",
            "to",
            "of",
            "in",
            "on",
            "at",
            "for",
            "with",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "it",
            "this",
            "that",
            "i",
            "you",
            "we",
            "they",
            "he",
            "she",
            "my",
            "your",
            "our",
            "their",
            "me",
            "us",
            "them",
            "do",
            "did",
            "does",
            "have",
            "has",
            "had",
            "not",
            "no",
            "yes",
            "just",
            "like",
            "what",
            "when",
            "where",
            "how",
            "why",
            "who",
            "which",
            "there",
            "here",
            "then",
            "than",
            "about",
            "from",
            "into",
            "out",
            "up",
            "down",
            "if",
            "because",
            "as",
            "can",
            "could",
            "would",
            "should",
            "will",
            "get",
            "got",
            "going",
            "really",
            "very",
            "much",
            "more",
            "some",
            "any",
            "all",
            "one",
            "know",
            "think",
            "thing",
            "things",
            "people",
            "said",
            "say",
            "make",
            "made",
            "want",
            "need",
            "even",
            "also",
            "only",
            "actually",
            "right",
            "okay",
            "yeah",
            "well",
            "don't",
            "it's",
            "that's",
            "i'm",
            "you're",
            "we're",
            "they're",
            "lot",
            "time",
            "way",
            "good",
            "every",
            "first",
            "now",
            "back",
            "still",
            "these",
            "those",
            "many",
        },
    },
    "ru": {
        "hook": {
            "секрет",
            "ошибка",
            "ошибки",
            "ошибку",
            "правда",
            "никогда",
            "хватит",
            "никто",
            "все",
            "главная",
            "худший",
            "лучший",
            "почему",
            "как",
            "неправильно",
            "миф",
            "реально",
            "шок",
            "проблема",
            "ложь",
            "ненавижу",
            "обожаю",
            "просто",
            "правило",
            "правила",
            "привычка",
            "привычки",
            "быстрее",
            "единственный",
            "причина",
            "изменило",
            "жалею",
            "провал",
            "деньги",
            "бросил",
            "бросить",
        },
        "hook_phrases": [
            "большинство людей",
            "вот почему",
            "никто не говорит",
            "что если",
            "главное правило",
            "номер один",
            "вам нужно",
            "вы должны",
            "если вы",
            "если ты",
            "вы знали",
            "знаете ли",
            "правда в том",
            "перестаньте",
            "проблема в том",
            "я ошибался",
        ],
        "payoff": [
            "вот почему",
            "поэтому",
            "главный урок",
            "ключ в том",
            "суть в том",
            "запомните",
            "итог",
            "в итоге",
            "что я понял",
            "секрет в том",
            "короче говоря",
            "вот как",
            "это изменило",
            "ответ простой",
            "работает",
        ],
        "story": [
            "когда я был",
            "когда я была",
            "я помню",
            "однажды",
            "в прошлом году",
            "много лет назад",
            "в первый раз",
            "раньше я",
            "я решил",
            "я решила",
            "я понял",
            "я поняла",
            "реальная история",
        ],
        "energy": {
            "очень",
            "огромный",
            "невероятно",
            "потрясающе",
            "ужасно",
            "абсолютно",
            "полностью",
            "буквально",
            "серьезно",
            "всегда",
            "каждый",
            "мгновенно",
            "мощный",
            "сильно",
        },
        "filler": {"ээ", "эм", "мм", "ну", "короче", "типа", "вот", "как бы", "значит", "так", "ладно"},
        "filler_phrases": ["как бы", "в общем", "то есть", "так сказать"],
        "back": {
            "и",
            "но",
            "а",
            "так",
            "потому",
            "который",
            "которая",
            "это",
            "этот",
            "эта",
            "эти",
            "он",
            "она",
            "они",
            "тоже",
            "потом",
            "или",
            "да",
            "ну",
            "вот",
        },
        "you": {"вы", "вас", "вам", "ваш", "ваша", "ты", "тебя", "тебе", "твой"},
        "stop": {
            "и",
            "в",
            "во",
            "не",
            "что",
            "он",
            "на",
            "я",
            "с",
            "со",
            "как",
            "а",
            "то",
            "все",
            "она",
            "так",
            "его",
            "но",
            "да",
            "ты",
            "к",
            "у",
            "же",
            "вы",
            "за",
            "бы",
            "по",
            "только",
            "ее",
            "мне",
            "было",
            "вот",
            "от",
            "меня",
            "еще",
            "нет",
            "о",
            "из",
            "ему",
            "теперь",
            "когда",
            "даже",
            "ну",
            "вдруг",
            "ли",
            "если",
            "уже",
            "или",
            "ни",
            "быть",
            "был",
            "него",
            "до",
            "вас",
            "нибудь",
            "опять",
            "уж",
            "вам",
            "ведь",
            "там",
            "потом",
            "себя",
            "ничего",
            "ей",
            "может",
            "они",
            "тут",
            "где",
            "есть",
            "надо",
            "ней",
            "для",
            "мы",
            "тебя",
            "их",
            "чем",
            "была",
            "сам",
            "чтоб",
            "без",
            "будто",
            "чего",
            "раз",
            "тоже",
            "себе",
            "под",
            "будет",
            "ж",
            "тогда",
            "кто",
            "этот",
            "того",
            "потому",
            "этого",
            "какой",
            "совсем",
            "ним",
            "здесь",
            "этом",
            "один",
            "почти",
            "мой",
            "тем",
            "чтобы",
            "нее",
            "сейчас",
            "были",
            "куда",
            "зачем",
            "всех",
            "никогда",
            "можно",
            "при",
            "наконец",
            "два",
            "об",
            "другой",
            "хоть",
            "после",
            "над",
            "больше",
            "тот",
            "через",
            "эти",
            "нас",
            "про",
            "всего",
            "них",
            "какая",
            "много",
            "разве",
            "три",
            "эту",
            "моя",
            "впрочем",
            "хорошо",
            "свою",
            "этой",
            "перед",
            "иногда",
            "лучше",
            "чуть",
            "том",
            "нельзя",
            "такой",
            "им",
            "более",
            "всегда",
            "конечно",
            "всю",
            "между",
            "это",
            "очень",
            "просто",
            "люди",
            "нужно",
            "знаете",
        },
    },
}
# Persian and Kazakh get the language-neutral signals (questions, numbers, pace, distinct words, length)
LEX["fa"] = {k: (set() if isinstance(v, set) else []) for k, v in LEX["en"].items()}
LEX["kk"] = LEX["fa"]

WEIGHTS = {
    "hook": 0.26,
    "standalone": 0.13,
    "distinct": 0.12,
    "payoff": 0.14,
    "pace": 0.10,
    "length": 0.10,
    "story": 0.08,
    "energy": 0.07,
}


@dataclass
class Settings:
    min_seconds: float = 15.0
    max_seconds: float = 60.0
    target_seconds: float = 35.0


@dataclass
class Candidate:
    start: float
    end: float
    first_word: int
    last_word: int
    text: str
    score: float = 0.0
    parts: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    hook: str = ""
    title: str = ""
    hashtags: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def as_dict(self) -> dict:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "first_word": self.first_word,
            "last_word": self.last_word,
            "text": self.text,
            "score": round(self.score, 4),
            "parts": {k: round(v, 3) for k, v in self.parts.items()},
            "reasons": self.reasons,
            "hook": self.hook,
            "title": self.title,
            "hashtags": self.hashtags,
        }


def tokens(text: str) -> list[str]:
    return [t.lower().strip("'’-") for t in TOKEN.findall(text) if t.strip("'’-")]


def _has_phrase(low: str, phrases: list[str]) -> bool:
    return any(p in low for p in phrases)


class Scorer:
    def __init__(self, words: list[Word], language: str | None = None):
        self.words = words
        self.sents = sentences(words)
        self.lang = language if language in LEX else language_of(" ".join(w.text for w in words[:400]))
        self.lex = LEX.get(self.lang, LEX["en"])
        # document frequency over sentences, so "distinct" rewards words specific to some part of the talk
        df: Counter[str] = Counter()
        for s in self.sents:
            df.update(set(self.content(s.text)))
        self.n_docs = max(1, len(self.sents))
        self.idf = {w: math.log((1 + self.n_docs) / (1 + c)) + 1 for w, c in df.items()}
        self.max_idf = math.log(1 + self.n_docs) + 1
        # sentences that are mostly filler ("so yeah, um, you know"): a clip that sags in the middle is worse
        self.weak = [self.filler(s.text) >= 0.12 or len(tokens(s.text)) < 3 for s in self.sents]

    def content(self, text: str) -> list[str]:
        stop = self.lex["stop"] or LEX["en"]["stop"]
        return [t for t in tokens(text) if len(t) > 3 and t not in stop and not t.isdigit()]

    # -------------------------------------------------------------- signals, each 0..1
    def hook(self, first: Sentence) -> tuple[float, list[str]]:
        low, toks = first.text.lower(), tokens(first.text)
        score, why = 0.0, []
        if first.text.rstrip().endswith(("?", "؟")):
            score += 0.45
            why.append("Opens with a question")
        if any(ch.isdigit() for ch in first.text) or _has_phrase(low, ["number one", "номер один"]):
            score += 0.25
            why.append("Opens with a number")
        hook_words = sum(t in self.lex["hook"] for t in toks)
        if hook_words or _has_phrase(low, self.lex["hook_phrases"]):
            score += 0.3 + 0.1 * min(2, hook_words)
            why.append("Strong opening line")
        if any(t in self.lex["you"] for t in toks[:8]):
            score += 0.15
            why.append("Talks to the viewer")
        if 4 <= len(toks) <= 16:
            score += 0.1
        return min(1.0, score), why

    def payoff(self, tail: list[Sentence]) -> float:
        low = " ".join(s.text for s in tail).lower()
        score = 0.7 if _has_phrase(low, self.lex["payoff"]) else 0.0
        last = tail[-1].text.rstrip()
        if last.endswith((".", "!", "?", "…", "؟")):
            score += 0.3
        return min(1.0, score)

    def story(self, text: str) -> float:
        low = text.lower()
        return 1.0 if _has_phrase(low, self.lex["story"]) else 0.0

    def energy(self, text: str) -> float:
        toks = tokens(text)
        if not toks:
            return 0.0
        hits = sum(t in self.lex["energy"] for t in toks) + 2 * text.count("!")
        return min(1.0, hits / max(4.0, len(toks) / 12))

    def filler(self, text: str) -> float:
        toks = tokens(text)
        if not toks:
            return 1.0
        low = text.lower()
        hits = sum(t in self.lex["filler"] for t in toks)
        hits += sum(low.count(p) for p in self.lex["filler_phrases"])
        return hits / len(toks)

    def pace(self, first: int, last: int) -> tuple[float, float]:
        """(pace score, share of the clip that is silence between words)."""
        ws = self.words[first : last + 1]
        span = ws[-1].end - ws[0].start
        if span <= 0:
            return 0.0, 1.0
        wps = len(ws) / span
        gaps = sum(max(0.0, b.start - a.end - 0.25) for a, b in itertools.pairwise(ws))
        dead = gaps / span
        if 2.0 <= wps <= 3.8:
            p = 1.0
        elif wps < 2.0:
            p = max(0.0, wps / 2.0)
        else:
            p = max(0.0, 1 - (wps - 3.8) / 2)
        return p, dead

    def distinct(self, text: str) -> float:
        words = self.content(text)
        if not words:
            return 0.0
        avg = sum(self.idf.get(w, self.max_idf) for w in words) / len(words)
        density = min(1.0, len(words) / max(1, len(tokens(text))) / 0.45)
        return min(1.0, (avg / self.max_idf) * 0.7 + density * 0.3)

    def standalone(self, first: Sentence) -> float:
        toks = tokens(first.text)
        if not toks:
            return 0.0
        return 0.0 if toks[0] in self.lex["back"] else 1.0

    def length_fit(self, duration: float, cfg: Settings) -> float:
        spread = max(8.0, (cfg.max_seconds - cfg.min_seconds) / 2.5)
        return math.exp(-(((duration - cfg.target_seconds) / spread) ** 2))

    # -------------------------------------------------------------- one window
    def score(self, i: int, j: int, cfg: Settings) -> Candidate:
        sents = self.sents[i : j + 1]
        text = " ".join(s.text for s in sents)
        first_word, last_word = sents[0].first, sents[-1].last
        start, end = sents[0].start, sents[-1].end
        hook, why = self.hook(sents[0])
        pace, dead = self.pace(first_word, last_word)
        parts = {
            "hook": hook,
            "standalone": self.standalone(sents[0]),
            "distinct": self.distinct(text),
            "payoff": self.payoff(sents[-2:]),
            "pace": pace,
            "length": self.length_fit(end - start, cfg),
            "story": self.story(text),
            "energy": self.energy(text),
        }
        filler, total = self.filler(text), sum(WEIGHTS[k] * v for k, v in parts.items())
        span = max(0.01, end - start)
        sag = sum(s.end - s.start for s, weak in zip(sents, self.weak[i : j + 1], strict=True) if weak) / span
        # a clip should carry one idea: a takeaway followed by a fresh hook means a second topic has started
        restarts = sum(
            1
            for a, b in itertools.pairwise(sents)
            if _has_phrase(a.text.lower(), self.lex["payoff"]) and self.hook(b)[0] >= 0.5
        )
        total -= 1.5 * filler + 0.8 * max(0.0, dead - 0.08) + 0.5 * sag + 0.12 * restarts
        reasons = list(why)
        if parts["payoff"] >= 0.7:
            reasons.append("Ends on a clear takeaway")
        if parts["story"]:
            reasons.append("Tells a story")
        if parts["standalone"] == 0:
            reasons.append("Starts mid-thought (may need context)")
        if filler > 0.06:
            reasons.append("Has filler words")
        if dead > 0.15:
            reasons.append("Has long pauses")
        if parts["distinct"] >= 0.75:
            reasons.append("Specific, on-topic content")
        if sag > 0.2:
            reasons.append("Has a slow stretch")
        if restarts:
            reasons.append("Covers two topics")
        parts["filler"], parts["dead_air"], parts["sag"], parts["restarts"] = filler, dead, sag, restarts
        return Candidate(start, end, first_word, last_word, text, total, parts, reasons)

    def candidates(self, cfg: Settings) -> list[Candidate]:
        out = []
        n = len(self.sents)
        for i in range(n):
            for j in range(i, n):
                d = self.sents[j].end - self.sents[i].start
                if d > cfg.max_seconds:
                    break
                if d >= cfg.min_seconds:
                    out.append(self.score(i, j, cfg))
        if not out and self.sents:  # a short video: offer the best single stretch that fits
            best = None
            for i in range(n):
                for j in range(i, n):
                    if self.sents[j].end - self.sents[i].start > cfg.max_seconds:
                        break
                    c = self.score(i, j, cfg)
                    if best is None or c.duration > best.duration:
                        best = c
            if best and best.duration >= 5:  # shorter than that isn't a clip
                out.append(best)
        return out


def overlap(a: Candidate, b: Candidate) -> float:
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


def how_many(duration: float) -> int:
    """About one clip for every two and a half minutes, between 3 and 12."""
    return max(3, min(12, round(duration / 150)))


def pick(
    words: list[Word],
    n: int | None = None,
    cfg: Settings | None = None,
    language: str | None = None,
    pool: int = 0,
) -> list[Candidate]:
    """The best non-overlapping clips, best first. With pool > n, returns that many (for an AI to re-rank)."""
    cfg = cfg or Settings()
    if not words:
        return []
    scorer = Scorer(words, language)
    duration = words[-1].end - words[0].start
    n = n or how_many(duration)
    want = max(n, pool)
    chosen: list[Candidate] = []
    for c in sorted(scorer.candidates(cfg), key=lambda c: (-c.score, c.start)):
        if all(overlap(c, o) <= 0.0 for o in chosen):
            chosen.append(c)
            if len(chosen) >= want:
                break
    for c in chosen:
        decorate(c, scorer)
    return chosen


# ---------------------------------------------------------------- titles and post text


def _shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(",;:-—")
    return cut + "…"


def decorate(c: Candidate, scorer: Scorer) -> None:
    sents = [s for s in scorer.sents if c.first_word <= s.first <= c.last_word]
    first = sents[0].text if sents else c.text
    # the on-screen hook: the opening line if it's short; otherwise the most "hooky" sentence
    if len(first) > 70 and len(sents) > 1:
        best = max(sents[:3], key=lambda s: scorer.hook(s)[0])
        first = best.text
    c.hook = _shorten(first.strip(" .,"), 60)
    c.title = c.hook[:1].upper() + c.hook[1:]
    counts = Counter(scorer.content(c.text))
    ranked = sorted(counts, key=lambda w: -counts[w] * scorer.idf.get(w, 1.0))
    tags = []
    for w in ranked:
        tag = re.sub(r"[^\w]", "", w)
        if tag and tag not in tags and len(tag) <= 20:
            tags.append(tag)
        if len(tags) == 4:
            break
    c.hashtags = ["#" + t for t in tags]
