"""Spoken test videos: the sample on the website, and the check with real speech recognition.

Speech comes from espeak-ng (a free text-to-speech program) and the "speaker" is a public-domain portrait that
moves across the frame halfway through, so face framing has something to follow. The voice is synthetic and clean,
so the speech check is a floor, not a measure of real rooms with real people.
"""

from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from . import media
from .evaluation import BANK, _found, _hit
from .highlights import pick
from .transcript import Word

FACE = Path(__file__).resolve().parent / "assets" / "speaker.jpg"
RATE = 22050

# The website's sample: a short fitness podcast with four strong moments among rambling.
SAMPLE_SCRIPT = [
    ("ramble", ["Okay so, um, welcome back to the show, can everyone hear me, okay, good.",
                "So yeah, today we're kind of talking about, you know, training and stuff, basically."]),
    ("highlight", ["Why do most beginners stop going to the gym after three weeks?",
                   "When I was nineteen I trained six days a week and gained nothing, because I never slept more "
                   "than five hours.",
                   "Start with fifteen minutes, three times a week, and add five minutes every second week.",
                   "That's why consistency beats intensity every time."]),
    ("ramble", ["And, uh, that thing we talked about last time, it was, I mean, sort of like that.",
                "Let me just check the chat, okay, yeah, I see some people, hi everyone."]),
    ("highlight", ["Here's the mistake that cost me two years of progress.",
                   "I used to skip warmups, then a shoulder injury kept me out of training for four months.",
                   "Record yourself once, watch it at double speed, and fix only the biggest problem.",
                   "The lesson is simple: protect your body before you add more weight."]),
    ("ramble", ["So, um, I think that's it for this part, uh, let me see the next slide.",
                "Which, I mean, you know, it depends, it really kind of depends on the person."]),
    ("highlight", ["Most people price their coaching completely wrong.",
                   "My first business sold training plans, and I priced them below cost for almost a year.",
                   "Charge for the result you deliver, not the hours you spend, and say the price out loud.",
                   "What I learned is that the price tells people how seriously to take you."]),
    ("ramble", ["Right, so, uh, we'll get back to that later, maybe, we'll see.",
                "Because, like, it's basically the same as the other one, you know."]),
    ("highlight", ["The truth is, motivation never shows up first.",
                   "Last year I tested training at six in the morning for sixty days, and the first week was "
                   "honestly terrible.",
                   "Write the target on paper, put it on the fridge, and check it every single morning.",
                   "Bottom line, small daily reps win over heroic weekends."]),
    ("ramble", ["Okay, that's all for today, thanks for watching, um, see you next week."]),
]  # fmt: skip


def have_espeak() -> bool:
    return shutil.which("espeak-ng") is not None


def _speak_line(text: str, voice: str, speed: int, tmp: Path) -> np.ndarray:
    path = tmp / "line.wav"
    subprocess.run(["espeak-ng", "-v", voice, "-s", str(speed), "-w", str(path), text], check=True,
                   capture_output=True)  # fmt: skip
    with wave.open(str(path)) as w:
        assert w.getframerate() == RATE and w.getsampwidth() == 2
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    # trim espeak's own silence so our timings are exact
    loud = np.nonzero(np.abs(audio) > 300)[0]
    return audio[loud[0] : loud[-1] + 1] if len(loud) else audio


def speak(segments: list[tuple[str, list[str]]], dst: Path, voice: str = "en-us", seed: int = 1):
    """Speak the segments into a WAV. Returns (gold highlight spans, estimated words, the full script)."""
    if not have_espeak():
        raise RuntimeError("espeak-ng is needed to make spoken test videos (apt install espeak-ng)")
    rng = random.Random(seed)
    parts: list[np.ndarray] = []
    gold: list[tuple[float, float]] = []
    words: list[Word] = []
    t = 0.6
    parts.append(np.zeros(int(0.6 * RATE), dtype=np.int16))
    with tempfile.TemporaryDirectory() as tmp:
        for kind, lines in segments:
            start = t
            for line in lines:
                speed = rng.randint(165, 180) if kind == "highlight" else rng.randint(140, 155)
                audio = _speak_line(line, voice, speed, Path(tmp))
                dur = len(audio) / RATE
                toks = line.split()
                weights = np.array([len(x) + 2 for x in toks], dtype=float)
                edges = np.concatenate([[0], np.cumsum(weights / weights.sum() * dur)])
                words += [Word(round(t + a, 3), round(t + b, 3), tok) for tok, a, b in
                          zip(toks, edges[:-1], edges[1:], strict=True)]  # fmt: skip
                parts.append(audio)
                t += dur
                gap = rng.uniform(0.3, 0.5) if kind == "highlight" else rng.uniform(0.8, 1.5)
                parts.append(np.zeros(int(gap * RATE), dtype=np.int16))
                t += gap
            if kind == "highlight":
                gold.append((round(start, 3), round(float(words[-1].end), 3)))
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.concatenate(parts).tobytes())
    return gold, words, " ".join(line for _, lines in segments for line in lines)


def make_video(audio: Path, dst: Path, seconds: float, face: Path = FACE) -> Path:
    """854x480 at 25 fps: the portrait on the left for the first half, on the right after, with the speech."""
    half = seconds / 2
    graph = (
        "[1:v]scale=-2:300[f];"
        f"[0:v][f]overlay=x='if(lt(t\\,{half:.2f})\\,120\\,500)':y=110,"
        "drawbox=x=0:y=440:w=iw:h=40:color=0x202830:t=fill[v]"
    )
    cmd = [
        *media.FF, "-f", "lavfi", "-i", f"color=c=0x3a4a5c:s=854x480:r=25:d={seconds:.2f}",
        "-loop", "1", "-framerate", "25", "-t", f"{seconds:.2f}", "-i", str(face), "-i", str(audio),
        "-filter_complex", graph, "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "28", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart",
        str(dst),
    ]  # fmt: skip
    r = media.run(cmd, timeout=600)
    if r.returncode != 0:
        raise media.MediaError(r.stderr.decode(errors="replace")[-400:])
    return dst


def make_sample(out_dir: Path, transcriber=None) -> dict:
    """Write sample.mp4 and sample.words.json (from real speech recognition when a transcriber is given)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "sample.wav"
        gold, words, _ = speak(SAMPLE_SCRIPT, wav)
        seconds = float(words[-1].end + 1.0)
        make_video(wav, out_dir / "sample.mp4", seconds)
        source = "script timing"
        if transcriber is not None:
            heard, _ = transcriber.words(wav, seconds, "en")
            if len(heard) > 50:
                words, source = heard, transcriber.name
    (out_dir / "sample.words.json").write_text(json.dumps([w.to_list() for w in words], ensure_ascii=False))
    return {"seconds": round(seconds, 1), "words": len(words), "highlights": gold, "words_from": source}


# ---------------------------------------------------------------- the check with real speech recognition


def _norm(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def wer(ref: list[str], hyp: list[str]) -> float:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / max(1, len(ref))


def talk_script(rng: random.Random, segments: int = 10, highlights: int = 3) -> list[tuple[str, list[str]]]:
    bank = BANK["en"]
    kinds = ["highlight"] * highlights + ["ramble"] * (segments - highlights)
    rng.shuffle(kinds)
    out = []
    for kind in kinds:
        if kind == "highlight":
            lines = [rng.choice(bank["hook"]), rng.choice(bank["body"]), *rng.sample(bank["detail"], 1),
                     rng.choice(bank["payoff"])]  # fmt: skip
        else:
            lines = rng.sample(bank["ramble"], 3)
        out.append((kind, lines))
    return out


SPEECH_GATES = {"max_wer": 0.25, "precision": 0.6, "recall": 0.6}


def speech_check(transcriber, talks: int = 3, seed: int = 11) -> dict:
    rng = random.Random(seed)
    rows = []
    for k in range(talks):
        script = talk_script(rng)
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "talk.wav"
            gold, est, text = speak(script, wav, seed=seed + k)
            heard, _ = transcriber.words(wav, est[-1].end + 1, "en")
        clips = pick(heard, len(gold), language="en")
        spans = [(c.start, c.end) for c in clips]
        rows.append({
            "seconds": round(est[-1].end, 1),
            "wer": round(wer(_norm(text), _norm(" ".join(w.text for w in heard))), 3),
            "precision": round(sum(_hit(s, gold) for s in spans) / max(1, len(spans)), 3),
            "recall": round(sum(_found(g, spans) for g in gold) / len(gold), 3),
            "clips": [{"start": round(c.start, 1), "end": round(c.end, 1), "hook": c.hook} for c in clips],
        })  # fmt: skip
    mean = lambda key: round(sum(r[key] for r in rows) / len(rows), 3)  # noqa: E731
    return {"model": transcriber.name, "talks": rows, "wer": mean("wer"), "precision": mean("precision"),
            "recall": mean("recall")}  # fmt: skip


def speech_failures(result: dict) -> list[str]:
    bad = []
    if result["wer"] > SPEECH_GATES["max_wer"]:
        bad.append(f"word error rate {result['wer']} > {SPEECH_GATES['max_wer']}")
    if result["precision"] < SPEECH_GATES["precision"]:
        bad.append(f"clips on a highlight {result['precision']} < {SPEECH_GATES['precision']}")
    if result["recall"] < SPEECH_GATES["recall"]:
        bad.append(f"highlights found {result['recall']} < {SPEECH_GATES['recall']}")
    return bad


def speech_markdown(result: dict) -> str:
    lines = [
        "# Real speech check",
        "",
        f"{len(result['talks'])} talks spoken by espeak-ng, heard by {result['model']}, "
        "clips picked from what was heard.",
        "",
        "| Talk | Length | Word errors | Clips on a highlight | Highlights found |",
        "|---|---|---|---|---|",
    ]
    for i, r in enumerate(result["talks"], 1):
        lines.append(f"| {i} | {r['seconds']} s | {r['wer']:.0%} | {r['precision']:.0%} | {r['recall']:.0%} |")
    lines.append(f"| all | | {result['wer']:.0%} | {result['precision']:.0%} | {result['recall']:.0%} |")
    bad = speech_failures(result)
    lines += ["", "All gates pass." if not bad else "Gates failed:\n" + "\n".join(f"- {b}" for b in bad)]
    return "\n".join(lines) + "\n"
