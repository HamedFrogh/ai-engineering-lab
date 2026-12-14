"""Audio handling with ffmpeg: turn anything a browser or phone records into small mono Opus files, and cut
long recordings into pieces so each transcription call stays small."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


class AudioError(Exception):
    """The file can't be used; the message is shown to the person."""


def available() -> bool:
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as e:
        raise AudioError("Reading this audio took too long.") from e


def probe(path: Path) -> dict:
    """Duration in seconds and the container's tags."""
    r = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:format_tags:stream_tags",
            "-of",
            "json",
            str(path),
        ],
        timeout=60,
    )
    if r.returncode != 0:
        raise AudioError("This file doesn't contain audio that can be read.")
    found = json.loads(r.stdout or b"{}")
    fmt = found.get("format", {})
    tags = {}
    for stream in found.get("streams") or []:
        tags.update({k.lower(): v for k, v in (stream.get("tags") or {}).items()})
    tags.update({k.lower(): v for k, v in (fmt.get("tags") or {}).items()})
    try:
        duration = float(fmt.get("duration"))
    except (TypeError, ValueError):
        duration = 0.0
    return {"duration": duration, "tags": tags}


def normalize(src: Path, dst: Path, max_seconds: float) -> float:
    """Convert to 16 kHz mono Opus (about 11 MB an hour) and return the duration in seconds.

    Browser recordings (WebM from MediaRecorder) often have no duration in their header, so the duration is
    read from the converted file. Anything longer than max_seconds is cut there.
    """
    r = _run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "24k", "-application", "voip",
            "-t", str(int(max_seconds)), "-map_metadata", "0", str(dst),
        ],
        timeout=max(120, max_seconds / 4),
    )  # fmt: skip
    if r.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
        dst.unlink(missing_ok=True)
        raise AudioError("This file doesn't contain audio that can be read.")
    duration = probe(dst)["duration"]
    if duration < 0.5:
        dst.unlink(missing_ok=True)
        raise AudioError("The recording is empty or shorter than a second.")
    return duration


def split(src: Path, out_dir: Path, piece_seconds: int) -> list[tuple[float, Path]]:
    """Cut into pieces of about piece_seconds; return (start time, path) for each piece."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("piece*.ogg"):
        old.unlink()
    r = _run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
            "-f", "segment", "-segment_time", str(piece_seconds), "-reset_timestamps", "1", "-c", "copy",
            str(out_dir / "piece%04d.ogg"),
        ],
        timeout=600,
    )  # fmt: skip
    pieces = sorted(out_dir.glob("piece*.ogg"))
    if r.returncode != 0 or not pieces:
        raise AudioError("The audio couldn't be cut into pieces.")
    out, start = [], 0.0
    for p in pieces:
        d = probe(p)["duration"]
        if d > 0.05:
            out.append((start, p))
        start += d
    return out


def samples(path: Path, rate: int = 16000):
    """The audio as 16 kHz mono float32 samples, decoded by ffmpeg (what speech models expect)."""
    import numpy as np

    r = _run(
        [
            *("ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path)),
            *("-f", "f32le", "-ac", "1", "-ar", str(rate), "-"),
        ],
        timeout=1800,
    )
    if r.returncode != 0:
        raise AudioError("This audio couldn't be decoded.")
    return np.frombuffer(r.stdout, dtype=np.float32)


def tone(dst: Path, seconds: float, freq: int = 440, title: str | None = None, fmt: str = "ogg") -> Path:
    """A test file: a quiet tone of a given length, optionally tagged (used by tests and the load test)."""
    codec = {"ogg": ["-c:a", "libopus"], "webm": ["-c:a", "libopus"], "wav": [], "mp3": ["-c:a", "libmp3lame"]}
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi"]
    cmd += ["-i", f"sine=frequency={freq}:duration={seconds}", "-ac", "1", "-ar", "16000", *codec.get(fmt, [])]
    if title:
        cmd += ["-metadata", f"title={title}"]
    cmd += [str(dst)]
    r = _run(cmd, timeout=120)
    if r.returncode != 0:
        raise AudioError(r.stderr.decode()[:300])
    return dst
