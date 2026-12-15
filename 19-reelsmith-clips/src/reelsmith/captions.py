"""Burned-in captions in the style short videos use: a few words at a time, big, with the spoken word highlighted.

Words are grouped into short chunks (at most a few words, broken at punctuation and pauses). Each chunk is shown
while it is spoken; inside it, one event per word draws the whole chunk with the current word in the highlight
colour. The output is an ASS subtitle file that ffmpeg's libass burns into the video, which handles Cyrillic,
Persian (right to left) and the rest without extra work.

People can fix a chunk's text in the editor. A fixed chunk keeps its timing; its new words share it evenly.
"""

from __future__ import annotations

from dataclasses import dataclass

from .transcript import Word

MAX_CHARS = 22
MAX_WORDS = 4
PAUSE_SPLIT = 0.45
FONT = "DejaVu Sans"


@dataclass
class Chunk:
    start: float
    end: float
    words: list[Word]

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass
class Style:
    name: str
    label: str
    upper: bool
    primary: str  # ASS colours are &HBBGGRR
    highlight: str | None
    outline: str
    box: bool
    size: float  # share of the video height
    position: float  # vertical centre of captions, share of the height from the top
    pop: bool = False


STYLES = {
    "bold": Style("bold", "Bold, yellow word", True, "&H00FFFFFF", "&H0000E5FF", "&H00000000", False, 0.046, 0.70),
    "clean": Style("clean", "Clean white", False, "&H00FFFFFF", None, "&H00000000", False, 0.044, 0.76),
    "box": Style("box", "Black box", False, "&H00FFFFFF", "&H0066FF33", "&H00000000", True, 0.042, 0.74),
    "pop": Style("pop", "Pop, green word", True, "&H00FFFFFF", "&H0055FF55", "&H00000000", False, 0.048, 0.66, True),
}
DEFAULT_STYLE = "bold"


def chunks(words: list[Word], start: float, end: float) -> list[Chunk]:
    """Group the words inside [start, end] into caption chunks (times relative to the source video)."""
    inside = [w for w in words if w.end > start + 0.01 and w.start < end - 0.01]
    out: list[Chunk] = []
    cur: list[Word] = []
    for i, w in enumerate(inside):
        cur.append(w)
        nxt = inside[i + 1] if i + 1 < len(inside) else None
        length = len(" ".join(x.text for x in cur))
        punct = w.text.rstrip().endswith((",", ".", "!", "?", ":", ";", "…", "؟", "،"))
        pause = nxt is not None and nxt.start - w.end >= PAUSE_SPLIT
        too_long = nxt is not None and length + 1 + len(nxt.text) > MAX_CHARS
        if nxt is None or punct or pause or too_long or len(cur) >= MAX_WORDS:
            out.append(Chunk(cur[0].start, cur[-1].end, cur))
            cur = []
    return out


def apply_edits(chs: list[Chunk], edits: dict[str, str] | None) -> list[Chunk]:
    """Replace the text of edited chunks (keyed by chunk index); an empty edit removes the chunk."""
    if not edits:
        return chs
    out = []
    for i, ch in enumerate(chs):
        new = edits.get(str(i))
        if new is None:
            out.append(ch)
            continue
        toks = new.split()
        if not toks:
            continue
        step = (ch.end - ch.start) / len(toks)
        out.append(
            Chunk(
                ch.start,
                ch.end,
                [Word(ch.start + k * step, ch.start + (k + 1) * step, t) for k, t in enumerate(toks)],
            )
        )
    return out


def _ass_time(t: float) -> str:
    cs = max(0, round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", " ")


def ass(
    chs: list[Chunk],
    clip_start: float,
    clip_end: float,
    width: int,
    height: int,
    style: str = DEFAULT_STYLE,
    hook: str = "",
    hook_seconds: float = 3.0,
    watermark: str = "",
) -> str:
    st = STYLES.get(style, STYLES[DEFAULT_STYLE])
    size = round(height * st.size)
    margin_v = round(height * (1 - st.position)) - size // 2
    border = 3 if st.box else 1
    outline = max(2, size // 9) if not st.box else max(4, size // 6)
    back = "&H99000000" if st.box else "&H00000000"
    hook_size = round(height * 0.036)
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding",
        f"Style: Cap,{FONT},{size},{st.primary},&H000000FF,{st.outline},{back},-1,0,0,0,100,100,0,0,{border},"
        f"{outline},0,2,{width // 12},{width // 12},{margin_v},1",
        f"Style: Hook,{FONT},{hook_size},&H00FFFFFF,&H000000FF,&H00000000,&HCC000000,-1,0,0,0,100,100,0,0,3,"
        f"{max(6, hook_size // 3)},0,8,{width // 14},{width // 14},{round(height * 0.09)},1",
        f"Style: Mark,{FONT},{round(height * 0.022)},&H80FFFFFF,&H000000FF,&H80000000,&H00000000,-1,0,0,0,100,100,0,0,"
        f"1,1,0,3,{width // 25},{width // 25},{round(height * 0.03)},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    total = clip_end - clip_start
    if hook.strip():
        text = _escape(hook.upper() if st.upper else hook)
        lines.append(f"Dialogue: 2,{_ass_time(0)},{_ass_time(min(hook_seconds, total))},Hook,,0,0,0,,{text}")
    if watermark:
        lines.append(f"Dialogue: 3,{_ass_time(0)},{_ass_time(total)},Mark,,0,0,0,,{_escape(watermark)}")
    for idx, ch in enumerate(chs):
        a = max(0.0, ch.start - clip_start)
        nxt = chs[idx + 1].start - clip_start if idx + 1 < len(chs) else total
        # keep a chunk on screen through short gaps so captions don't flicker
        b = min(total, max(ch.end - clip_start, min(nxt, ch.end - clip_start + 0.6)))
        if b <= a:
            continue
        texts = [_escape(w.text.upper() if st.upper else w.text) for w in ch.words]
        if st.highlight is None:
            lines.append(f"Dialogue: 1,{_ass_time(a)},{_ass_time(b)},Cap,,0,0,0,,{' '.join(texts)}")
            continue
        for k, w in enumerate(ch.words):
            wa = a if k == 0 else max(a, w.start - clip_start)
            wb = b if k == len(ch.words) - 1 else max(wa, ch.words[k + 1].start - clip_start)
            if wb <= wa:
                continue
            parts = []
            for m, t in enumerate(texts):
                if m == k:
                    pop = r"\fscx108\fscy108" if st.pop else ""
                    parts.append(f"{{\\c{st.highlight}{pop}}}{t}{{\\c{st.primary}\\fscx100\\fscy100}}")
                else:
                    parts.append(t)
            lines.append(f"Dialogue: 1,{_ass_time(wa)},{_ass_time(wb)},Cap,,0,0,0,,{' '.join(parts)}")
    return "\n".join(lines) + "\n"


def srt_cues(chs: list[Chunk], clip_start: float, clip_end: float) -> list[tuple[float, float, str]]:
    total = clip_end - clip_start
    return [
        (max(0.0, c.start - clip_start), min(total, c.end - clip_start), c.text)
        for c in chs
        if c.end - clip_start > 0 and c.start - clip_start < total
    ]
