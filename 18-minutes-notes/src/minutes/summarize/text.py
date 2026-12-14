"""Small text tools shared by the summarizers: sentences with times, words, stop words, fillers."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..transcribe.base import Segment

WORD = re.compile(r"[A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі0-9']+")
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
CYRILLIC = re.compile(r"[А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]")

STOP_EN = set(
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "aren't",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "can't",
        "cannot",
        "could",
        "couldn't",
        "did",
        "didn't",
        "do",
        "does",
        "doesn't",
        "doing",
        "don't",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "get",
        "got",
        "had",
        "hadn't",
        "has",
        "hasn't",
        "have",
        "haven't",
        "having",
        "he",
        "he'd",
        "he'll",
        "he's",
        "her",
        "here",
        "here's",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "how's",
        "i",
        "i'd",
        "i'll",
        "i'm",
        "i've",
        "if",
        "in",
        "into",
        "is",
        "isn't",
        "it",
        "it's",
        "its",
        "itself",
        "just",
        "let's",
        "like",
        "me",
        "more",
        "most",
        "mustn't",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "ought",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "really",
        "same",
        "shan't",
        "she",
        "she'd",
        "she'll",
        "she's",
        "should",
        "shouldn't",
        "so",
        "some",
        "such",
        "than",
        "that",
        "that's",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "there's",
        "these",
        "they",
        "they'd",
        "they'll",
        "they're",
        "they've",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "wasn't",
        "we",
        "we'd",
        "we'll",
        "we're",
        "we've",
        "were",
        "weren't",
        "what",
        "what's",
        "when",
        "when's",
        "where",
        "where's",
        "which",
        "while",
        "who",
        "who's",
        "whom",
        "why",
        "why's",
        "will",
        "with",
        "won't",
        "would",
        "wouldn't",
        "you",
        "you'd",
        "you'll",
        "you're",
        "you've",
        "your",
        "yours",
        "yourself",
        "yourselves",
        "okay",
        "ok",
        "yeah",
        "yes",
        "um",
        "uh",
        "erm",
        "hmm",
        "right",
        "well",
        "actually",
        "basically",
        "maybe",
        "probably",
        "gonna",
        "wanna",
        "kind",
        "sort",
        "thing",
        "things",
        "stuff",
        "going",
        "go",
        "think",
        "know",
        "mean",
        "say",
        "said",
        "see",
        "look",
        "lot",
        "need",
        "want",
        "make",
        "get",
        "guess",
        "sure",
        "one",
        "two",
        "also",
        "still",
        "even",
        "back",
        "much",
        "many",
        "way",
        "pretty",
        "quite",
        "already",
        "today",
        "tomorrow",
        "week",
        "next",
        "last",
        "good",
        "great",
    ]
)
STOP_RU = set(
    [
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
        "всё",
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
        "её",
        "мне",
        "было",
        "вот",
        "от",
        "меня",
        "еще",
        "ещё",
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
        "неё",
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
        "эта",
        "эти",
        "короче",
        "типа",
        "значит",
        "просто",
        "вообще",
        "давайте",
        "окей",
        "ладно",
        "так",
        "вот",
        "очень",
        "нужно",
        "будем",
        "сегодня",
        "завтра",
        "неделе",
    ]
)
FILLERS = re.compile(
    r"\b(?:um+|uh+|erm+|hmm+|you know,?|i mean,?|sort of|kind of|ну|э+|эм+|типа|короче|как бы)\b[,.]?\s*",
    re.IGNORECASE,
)
LEADING = re.compile(r"^(?:(?:so|and|okay|ok|well|right|alright|also|but|ну|так|вот|и|а|итак|ладно)\b[,]?\s+)+", re.I)


@dataclass
class Sentence:
    text: str
    at: float  # start time of the segment the sentence begins in
    index: int


def language(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    return "ru" if sum(bool(CYRILLIC.match(c)) for c in letters) / len(letters) > 0.3 else "en"


def words(text: str) -> list[str]:
    return [w.lower().strip("'") for w in WORD.findall(text)]


def content_words(text: str) -> list[str]:
    return [w for w in words(text) if len(w) > 2 and w not in STOP_EN and w not in STOP_RU and not w.isdigit()]


def stem(word: str) -> str:
    """A crude stem so 'budgets'/'budget' and 'бюджета'/'бюджет' count as the same word."""
    w = word.lower()
    for suffix in ("ings", "ing", "ed", "es", "s", "ами", "ями", "ов", "ев", "ей", "ах", "ях", "ом", "ем", "ой",
                   "ый", "ий", "ая", "ое", "ые", "ие", "ам", "ям", "а", "я", "у", "ю", "е", "ы", "и", "о"):  # fmt: skip
        if len(w) - len(suffix) >= 4 and w.endswith(suffix):
            return w[: -len(suffix)]
    return w


def tidy(text: str) -> str:
    text = FILLERS.sub("", text)
    text = re.sub(r"\b(\w+)( \1\b)+", r"\1", text, flags=re.IGNORECASE)  # "the the" -> "the"
    text = LEADING.sub("", text.strip())
    text = re.sub(r"\s+([,.!?])", r"\1", " ".join(text.split()))
    return text[:1].upper() + text[1:] if text else text


def sentences(segments: list[Segment]) -> list[Sentence]:
    """Split the transcript into sentences, even when a sentence runs across two segments."""
    stream, starts = "", []  # starts: (char offset, segment start time)
    for seg in segments:
        if stream:
            stream += " "
        starts.append((len(stream), seg.start))
        stream += seg.text.strip()
    out: list[Sentence] = []
    pos = 0
    pieces = SENTENCE_END.split(stream)
    for piece in pieces:
        offset = stream.find(piece, pos)
        pos = offset + len(piece)
        # long runs with no punctuation (some speech models leave it out): cut at about 40 words
        chunk_words = piece.split()
        chunks = [" ".join(chunk_words[i : i + 40]) for i in range(0, len(chunk_words), 40)] or [piece]
        sub_offset = offset
        for chunk in chunks:
            at = 0.0
            for off, t in starts:
                if off <= sub_offset:
                    at = t
                else:
                    break
            if chunk.strip():
                out.append(Sentence(chunk.strip(), at, len(out)))
            sub_offset += len(chunk) + 1
    return out


def overlap(a: str, b: str) -> float:
    """Share of a's content-word stems that also appear in b."""
    sa = {stem(w) for w in content_words(a)}
    if not sa:
        return 0.0
    sb = {stem(w) for w in content_words(b)}
    return len(sa & sb) / len(sa)


def clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"
