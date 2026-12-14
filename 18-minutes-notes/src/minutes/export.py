"""Download a note as Markdown, plain text, subtitles (SRT/VTT) or PDF."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from fpdf import FPDF

from .summarize.text import clock

FORMATS = {
    "md": "text/markdown; charset=utf-8",
    "txt": "text/plain; charset=utf-8",
    "srt": "application/x-subrip; charset=utf-8",
    "vtt": "text/vtt; charset=utf-8",
    "pdf": "application/pdf",
}
FONT_DIRS = [Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/dejavu"), Path("/Library/Fonts")]

LABELS = {
    "en": {
        "summary": "Summary",
        "points": "Key points",
        "actions": "Action items",
        "decisions": "Decisions",
        "questions": "Open questions",
        "transcript": "Transcript",
        "owner": "Owner",
        "due": "due",
        "recorded": "Recorded",
        "length": "Length",
        "truncated": "Only the first {n} minutes were transcribed.",
        "none": "No transcript yet.",
    },
    "ru": {
        "summary": "Кратко",
        "points": "Главное",
        "actions": "Задачи",
        "decisions": "Решения",
        "questions": "Открытые вопросы",
        "transcript": "Расшифровка",
        "owner": "Ответственный",
        "due": "срок",
        "recorded": "Записано",
        "length": "Длительность",
        "truncated": "Расшифрованы только первые {n} минут.",
        "none": "Расшифровки пока нет.",
    },
}


def filename(note: dict, ext: str) -> str:
    base = re.sub(r"[^\w\- ]+", "", note["title"], flags=re.UNICODE).strip().replace(" ", "-")[:60] or "note"
    return f"{base}.{ext}"


def _labels(note: dict) -> dict:
    lang = (note.get("summary") or {}).get("language") or (note.get("language") or "en")
    return LABELS["ru" if lang.startswith("ru") else "en"]


def _header(note: dict) -> tuple[str, str]:
    when = datetime.fromisoformat(note["created_at"]).strftime("%Y-%m-%d %H:%M UTC")
    return when, clock(note["duration"] or 0)


def markdown(note: dict, plain: bool = False) -> str:
    t = _labels(note)
    s = note.get("summary") or {}
    when, length = _header(note)
    h1, h2, bullet = ("", "", "- ") if plain else ("# ", "## ", "- ")
    out = [f"{h1}{note['title']}", "", f"{t['recorded']}: {when} · {t['length']}: {length}", ""]
    if s.get("truncated_at_minutes"):
        out += [t["truncated"].format(n=s["truncated_at_minutes"]), ""]
    if s:
        out += [f"{h2}{t['summary']}", "", s.get("overview", ""), ""]
        if s.get("key_points"):
            out += [f"{h2}{t['points']}", ""] + [f"{bullet}[{clock(p['at'])}] {p['text']}" for p in s["key_points"]]
            out.append("")
        if s.get("action_items"):
            out += [f"{h2}{t['actions']}", ""]
            for a in s["action_items"]:
                box = "" if plain else "[ ] "
                who = f"{a['owner']}: " if a.get("owner") else ""
                due = f" ({t['due']} {a['due']})" if a.get("due") else ""
                out.append(f"{bullet}{box}{who}{a['task']}{due} [{clock(a['at'])}]")
            out.append("")
        for key, label in (("decisions", t["decisions"]), ("questions", t["questions"])):
            if s.get(key):
                out += [f"{h2}{label}", ""] + [f"{bullet}[{clock(d['at'])}] {d['text']}" for d in s[key]] + [""]
    out += [f"{h2}{t['transcript']}", ""]
    if note["segments"]:
        out += [f"[{clock(g['start'])}] {g['text']}" + ("" if plain else "  ") for g in note["segments"]]
    else:
        out.append(t["none"])
    return "\n".join(out).rstrip() + "\n"


def _stamp(seconds: float, sep: str) -> str:
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def srt(note: dict) -> str:
    blocks = [
        f"{i}\n{_stamp(g['start'], ',')} --> {_stamp(g['end'], ',')}\n{g['text']}\n"
        for i, g in enumerate(note["segments"], 1)
    ]
    return "\n".join(blocks)


def vtt(note: dict) -> str:
    blocks = [f"{_stamp(g['start'], '.')} --> {_stamp(g['end'], '.')}\n{g['text']}\n" for g in note["segments"]]
    return "WEBVTT\n\n" + "\n".join(blocks)


def _font(pdf: FPDF) -> str:
    for d in FONT_DIRS:
        regular, bold = d / "DejaVuSans.ttf", d / "DejaVuSans-Bold.ttf"
        if regular.exists():
            pdf.add_font("DejaVu", "", str(regular))
            pdf.add_font("DejaVu", "B", str(bold if bold.exists() else regular))
            return "DejaVu"
    return "Helvetica"  # no Unicode font found: non-Latin letters are replaced below


def pdf(note: dict) -> bytes:
    doc = FPDF(format="A4")
    doc.set_margins(18, 18, 18)
    doc.set_auto_page_break(True, 18)
    doc.add_page()
    family = _font(doc)

    def safe(text: str) -> str:
        return text if family != "Helvetica" else text.encode("latin-1", "replace").decode("latin-1")

    def para(text: str, size: int = 11, style: str = "", gap: float = 1.5) -> None:
        doc.set_font(family, style, size)
        doc.multi_cell(0, size * 0.5, safe(text), new_x="LMARGIN", new_y="NEXT")
        doc.ln(gap)

    for line in markdown(note, plain=True).splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped == note["title"] and doc.page_no() == 1 and doc.get_y() < 30:
            para(stripped, 18, "B", 3)
        elif stripped in _labels(note).values():
            doc.ln(2)
            para(stripped, 13, "B", 1)
        else:
            para(stripped, 10 if stripped.startswith("[") else 11)
    return bytes(doc.output())


def render(note: dict, fmt: str) -> bytes:
    if fmt == "md":
        return markdown(note).encode()
    if fmt == "txt":
        return markdown(note, plain=True).encode()
    if fmt == "srt":
        return srt(note).encode()
    if fmt == "vtt":
        return vtt(note).encode()
    if fmt == "pdf":
        return pdf(note)
    raise ValueError(fmt)
