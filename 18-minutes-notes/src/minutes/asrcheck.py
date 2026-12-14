"""A check with real speech recognition: scripts are spoken by espeak-ng, put through the same pipeline as a real
upload (ffmpeg, cutting into parts, the speech model, the summary), and scored against the script.

The voice is synthetic and clean, so this is a floor, not a measure of real rooms with real people."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .config import Settings
from .jobs import Pipeline, drain
from .store import Store
from .transcribe.base import Transcriber

GATES = {"max_wer": 0.30, "min_action_items_found": 0.75}


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def wer(ref: list[str], hyp: list[str]) -> float:
    """Word error rate: edits needed to turn what was heard into what was said, per word said."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / max(1, len(ref))


def speak(lines: list[str], dst: Path) -> Path:
    if not shutil.which("espeak-ng"):
        raise RuntimeError("espeak-ng is needed to make the test speech")
    wav = dst.with_suffix(".wav")
    # a pause between lines, as between people speaking
    text = " ".join(line + " [[_:400]]" for line in lines)
    subprocess.run(["espeak-ng", "-v", "en-us", "-s", "150", "-m", "-w", str(wav), text], check=True)
    return wav


def run(folder: Path, transcriber: Transcriber | None = None, piece_minutes: int = 1) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        settings = Settings.for_tests(tmp / "data", transcriber="whisper", piece_minutes=piece_minutes)
        store = Store(settings)
        pipeline = Pipeline(store, transcriber, use_default_summarizer=False)
        store.signup("asr@example.com", "correct horse battery")
        user = store.session(store.login("asr@example.com", "correct horse battery")[0])[0]
        rows = []
        for script in sorted(folder.glob("*.json")):
            data = json.loads(script.read_text())
            wav = speak(data["lines"], tmp / script.stem)
            nid = store.create_note(user, "record", consent=True, language="en")
            store.append_chunk(user.id, nid, 0, wav.read_bytes())
            store.finish_recording(user.id, nid)
            drain(pipeline)
            note = store.note(user.id, nid)
            heard = " ".join(s["text"] for s in note["segments"])
            found = 0
            acts = (note["summary"] or {}).get("action_items", [])
            for gold in data["actions"]:
                found += any(
                    (a.get("owner") or "").lower() == gold["owner"].lower()
                    and all(w in a["task"].lower() for w in gold["words"])
                    for a in acts
                )
            rows.append(
                {
                    "script": script.stem,
                    "status": note["status"],
                    "error": note.get("error"),
                    "seconds": round(note["duration"] or 0, 1),
                    "wer": round(wer(words(" ".join(data["lines"])), words(heard)), 3),
                    "action_items_expected": len(data["actions"]),
                    "action_items_found": found,
                    "heard": heard,
                }
            )
    total_expected = sum(r["action_items_expected"] for r in rows)
    return {
        "transcriber": getattr(pipeline.transcriber, "name", "custom"),
        "scripts": rows,
        "mean_wer": round(sum(r["wer"] for r in rows) / max(1, len(rows)), 3),
        "action_items_found": round(sum(r["action_items_found"] for r in rows) / max(1, total_expected), 3),
    }


def failures(result: dict) -> list[str]:
    bad = [
        f"{r['script']} did not finish ({r['status']}: {r.get('error') or 'no error message'})"
        for r in result["scripts"]
        if r["status"] != "done"
    ]
    if result["mean_wer"] > GATES["max_wer"]:
        bad.append(f"word error rate {result['mean_wer']} is above {GATES['max_wer']}")
    if result["action_items_found"] < GATES["min_action_items_found"]:
        bad.append(f"found {result['action_items_found']:.0%} of spoken action items, below the gate")
    return bad


def markdown(result: dict) -> str:
    out = [
        f"## Real speech recognition ({result['transcriber']}, synthetic voice)",
        "",
        "| Script | Length | Word error rate | Action items found |",
        "|---|---|---|---|",
    ]
    for r in result["scripts"]:
        found = f"{r['action_items_found']} / {r['action_items_expected']}"
        out.append(f"| {r['script']} | {r['seconds']} s | {r['wer']:.1%} | {found} |")
    out += [
        "",
        f"Mean word error rate {result['mean_wer']:.1%}; action items found {result['action_items_found']:.0%}.",
    ]
    for r in result["scripts"]:
        if r["action_items_found"] < r["action_items_expected"]:
            out += ["", f"What was heard in {r['script']}, which missed an action item: {r['heard']}"]
    return "\n".join(out) + "\n"
