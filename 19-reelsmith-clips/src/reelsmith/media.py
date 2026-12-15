"""Everything that touches video files goes through ffmpeg here: reading a video's details, pulling out the audio
for speech recognition, sampling small frames for face finding, thumbnails, and rendering the finished clip."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class MediaError(Exception):
    """The file can't be used; the message is shown to the person."""


@dataclass
class VideoInfo:
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    has_video: bool

    @property
    def portrait(self) -> bool:
        return self.height > self.width


def available() -> bool:
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def run(cmd: list[str], timeout: float, cwd: Path | None = None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, timeout=timeout, check=False, cwd=cwd)
    except subprocess.TimeoutExpired as e:
        raise MediaError("Working on this video took too long.") from e


FF = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]


def probe(path: Path) -> VideoInfo:
    r = run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height,avg_frame_rate"
         ":stream_side_data=rotation:stream_tags=rotate", "-of", "json", str(path)],
        timeout=60,
    )  # fmt: skip
    if r.returncode != 0:
        raise MediaError("This file isn't a video or audio file that can be read.")
    data = json.loads(r.stdout or b"{}")
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video" and s.get("width")), None)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    try:
        duration = float((data.get("format") or {}).get("duration") or 0)
    except ValueError:
        duration = 0.0
    width = height = 0
    fps = 30.0
    if video:
        width, height = int(video["width"]), int(video["height"])
        rotation = 0
        for side in video.get("side_data_list") or []:
            rotation = int(side.get("rotation", 0) or 0)
        rotation = rotation or int((video.get("tags") or {}).get("rotate", 0) or 0)
        if abs(rotation) % 180 == 90:  # phone videos stored sideways: ffmpeg rotates them when decoding
            width, height = height, width
        num, _, den = str(video.get("avg_frame_rate") or "30/1").partition("/")
        try:
            fps = float(num) / float(den or 1) if float(den or 1) else 30.0
        except ValueError:
            fps = 30.0
    if duration <= 0.5 or not (video or has_audio):
        raise MediaError("This file is empty or has no picture or sound.")
    return VideoInfo(duration, width, height, fps if fps > 0 else 30.0, has_audio, video is not None)


def extract_audio(src: Path, dst: Path, max_seconds: float) -> None:
    """16 kHz mono WAV for speech recognition (cut at max_seconds)."""
    r = run([*FF, "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-t", str(max_seconds), str(dst)],
            timeout=max(300, max_seconds / 2))  # fmt: skip
    if r.returncode != 0 or not dst.exists() or dst.stat().st_size < 1000:
        dst.unlink(missing_ok=True)
        raise MediaError("The sound in this video couldn't be read.")


def samples(path: Path, rate: int = 16000) -> np.ndarray:
    r = run([*FF, "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(rate), "-"], timeout=3600)
    if r.returncode != 0:
        raise MediaError("This audio couldn't be decoded.")
    return np.frombuffer(r.stdout, dtype=np.float32)


def frames(src: Path, info: VideoInfo, start: float, duration: float, fps: float = 2.0, width: int = 320):
    """Small BGR frames sampled from a stretch of the video: (times, array of shape [n, h, w, 3])."""
    if not info.has_video:
        return [], np.zeros((0, 1, 1, 3), np.uint8)
    w = width
    h = max(2, round(info.height * w / info.width / 2) * 2)
    r = run(
        [*FF, "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(src),
         "-vf", f"fps={fps},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        timeout=max(120, duration * 2),
    )  # fmt: skip
    if r.returncode != 0:
        raise MediaError("Frames couldn't be read from this video.")
    n = len(r.stdout) // (w * h * 3)
    arr = np.frombuffer(r.stdout[: n * w * h * 3], dtype=np.uint8).reshape(n, h, w, 3)
    times = [start + (k + 0.5) / fps for k in range(n)]
    return times, arr


def thumbnail(src: Path, info: VideoInfo, at: float, crop_x_center: float | None, dst: Path) -> None:
    """A 9:16 picture of the clip for the list (centre of crop given as a share of the width)."""
    if not info.has_video:
        return
    vf = vertical_crop_filter(info, crop_x_center) + ",scale=270:480"
    r = run([*FF, "-ss", f"{at:.3f}", "-i", str(src), "-frames:v", "1", "-vf", vf, "-q:v", "5", str(dst)], timeout=60)
    if r.returncode != 0:
        dst.unlink(missing_ok=True)


def crop_size(info: VideoInfo) -> tuple[int, int]:
    """The largest 9:16 window inside the frame (even sizes)."""
    if info.width * 16 >= info.height * 9:
        h = info.height - info.height % 2
        w = min(info.width, round(h * 9 / 16 / 2) * 2)
    else:
        w = info.width - info.width % 2
        h = min(info.height, round(w * 16 / 9 / 2) * 2)
    return w, h


def vertical_crop_filter(info: VideoInfo, x_center: float | None) -> str:
    cw, ch = crop_size(info)
    cx = 0.5 if x_center is None else x_center
    x = min(max(0, round(cx * info.width - cw / 2)), info.width - cw)
    y = (info.height - ch) // 2
    return f"crop={cw}:{ch}:{x}:{y}"


def crop_x_expression(info: VideoInfo, shots: list[tuple[float, float]]) -> str:
    """Piecewise crop position: shots are (start time in the clip, x centre as a share of the width)."""
    cw, _ = crop_size(info)

    def px(c: float) -> int:
        return min(max(0, round(c * info.width - cw / 2)), info.width - cw)

    if not shots:
        return str(px(0.5))
    expr = str(px(shots[-1][1]))
    for k in range(len(shots) - 2, -1, -1):
        expr = f"if(lt(t\\,{shots[k + 1][0]:.3f})\\,{px(shots[k][1])}\\,{expr})"
    return expr


@dataclass
class RenderSpec:
    src: Path
    info: VideoInfo
    start: float
    end: float
    out: Path
    workdir: Path
    ass_name: str  # subtitle file inside workdir
    layout: str  # track | center | fit
    shots: list[tuple[float, float]]
    width: int = 1080
    height: int = 1920
    preset: str = "veryfast"
    crf: int = 21
    loudnorm: bool = True


def render_command(spec: RenderSpec) -> list[str]:
    W, H, info = spec.width, spec.height, spec.info
    dur = spec.end - spec.start
    pre = "setpts=PTS-STARTPTS"
    fps = ",fps=30" if info.fps > 30.5 else ""
    if not info.has_video:  # audio only: captions on a dark background
        graph = f"color=c=0x101418:s={W}x{H}:r=30:d={dur:.3f},ass={spec.ass_name}[v]"
        inputs = ["-i", str(spec.src)]
        vmap = "[v]"
    else:
        inputs = ["-i", str(spec.src)]
        vmap = "[v]"
        if spec.layout == "fit" or (info.portrait and spec.layout != "fit" and _near_vertical(info)):
            graph = (
                f"[0:v]{pre}{fps},split[a][b];"
                f"[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=24:2,eq=brightness=-0.08[bg];"
                f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,ass={spec.ass_name}[v]"
            )
        else:
            cw, ch = crop_size(info)
            y = (info.height - ch) // 2
            shots = spec.shots if spec.layout == "track" else [(0.0, 0.5)]
            x = crop_x_expression(info, shots)
            graph = f"[0:v]{pre}{fps},crop={cw}:{ch}:{x}:{y},scale={W}:{H},setsar=1,ass={spec.ass_name}[v]"
    cmd = [*FF, "-ss", f"{spec.start:.3f}", "-t", f"{dur:.3f}", *inputs, "-filter_complex", graph, "-map", vmap]
    if info.has_audio:
        cmd += ["-map", "0:a:0", "-c:a", "aac", "-b:a", "128k", "-ar", "44100"]
        if spec.loudnorm:
            cmd += ["-af", "loudnorm=I=-14:TP=-1.5:LRA=11"]
    cmd += ["-c:v", "libx264", "-preset", spec.preset, "-crf", str(spec.crf), "-pix_fmt", "yuv420p"]
    cmd += ["-movflags", "+faststart", "-t", f"{dur:.3f}", str(spec.out)]
    return cmd


def _near_vertical(info: VideoInfo) -> bool:
    return info.height > 0 and abs(info.width / info.height - 9 / 16) < 0.08


def render(spec: RenderSpec) -> None:
    spec.out.unlink(missing_ok=True)
    timeout = max(600, (spec.end - spec.start) * 40)
    r = run(render_command(spec), timeout=timeout, cwd=spec.workdir)
    if r.returncode != 0 or not spec.out.exists() or spec.out.stat().st_size == 0:
        spec.out.unlink(missing_ok=True)
        raise MediaError("The clip couldn't be made: " + r.stderr.decode(errors="replace")[-300:])


# ---------------------------------------------------------------- test media


def synth_video(dst: Path, seconds: float, width: int = 640, height: int = 360, tone: bool = True) -> Path:
    """A test video: moving test pattern with a tone (tests and the load test)."""
    cmd = [*FF, "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate=25:duration={seconds}"]
    if tone:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=330:duration={seconds}", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(dst)]
    r = run(cmd, timeout=300)
    if r.returncode != 0:
        raise MediaError(r.stderr.decode()[-300:])
    return dst
