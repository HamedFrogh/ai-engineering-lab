"""Keeping the speaker in a vertical frame.

A landscape video is cropped to 9:16. To decide where, small frames are sampled twice a second and faces are found
with YuNet (a 230 KB face detector that ships with OpenCV's model zoo, MIT licence). The crop follows the main face,
but like a camera operator rather than a jittery tracker: it holds still and only cuts to a new position when the
face has clearly moved for a moment. If no face is found in most frames (slides, screen recordings, b-roll), the
clip uses the "fit" layout instead: the whole frame over a blurred copy of itself.
"""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass
from importlib import resources

import numpy as np

MOVE_THRESHOLD = 0.10  # a cut needs the face to move more than this share of the frame width
HOLD_SECONDS = 1.0  # ...and stay moved this long
MIN_FACE_SHARE = 0.4  # below this share of frames with a face, use the fit layout

_lock = threading.Lock()
_detectors: dict[tuple[int, int], object] = {}


@dataclass
class Plan:
    layout: str  # track | fit
    shots: list[tuple[float, float]]  # (seconds from clip start, x centre as share of width)
    face_share: float
    centre: float  # a single representative x centre (for thumbnails)

    def as_dict(self) -> dict:
        return {"layout": self.layout, "shots": self.shots, "face_share": round(self.face_share, 3),
                "centre": round(self.centre, 4)}  # fmt: skip


def _detector(w: int, h: int):
    import cv2

    with contextlib.suppress(AttributeError):  # OpenCV prints harmless backend warnings otherwise
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    key = (w, h)
    with _lock:
        if key not in _detectors:
            model = resources.files("reelsmith").joinpath("assets/face_detection_yunet_2023mar.onnx")
            _detectors[key] = cv2.FaceDetectorYN.create(str(model), "", (w, h), 0.7, 0.3, 50)
        return _detectors[key]


def find_faces(frame: np.ndarray) -> list[tuple[float, float, float]]:
    """Faces in one BGR frame as (x centre share, y centre share, area share), biggest first."""
    h, w = frame.shape[:2]
    det = _detector(w, h)
    with _lock:  # the detector object isn't safe to share between threads
        _, faces = det.detect(frame)
    if faces is None:
        return []
    out = []
    for f in faces:
        x, y, fw, fh, score = (float(v) for v in f[:5])
        if score < 0.7 or fw <= 0 or fh <= 0:
            continue
        out.append(((x + fw / 2) / w, (y + fh / 2) / h, (fw * fh) / (w * h)))
    return sorted(out, key=lambda f: -f[2])


def track(times: list[float], faces_per_frame: list[list[tuple[float, float, float]]], clip_start: float) -> Plan:
    """Turn per-frame faces into a few steady shots."""
    n = len(times)
    if n == 0:
        return Plan("fit", [], 0.0, 0.5)
    with_face = [i for i in range(n) if faces_per_frame[i]]
    share = len(with_face) / n
    if share < MIN_FACE_SHARE:
        return Plan("fit", [], share, 0.5)
    # follow the face nearest to the one followed before (not simply the biggest), so two people of the same
    # size don't make the crop flip back and forth
    target: list[float | None] = []
    prev: float | None = None
    for faces in faces_per_frame:
        if not faces:
            target.append(None)
            continue
        if prev is None:
            pick = faces[0][0]
        else:
            biggest = faces[0][2]
            near = [f for f in faces if f[2] >= biggest * 0.5]
            pick = min(near, key=lambda f: abs(f[0] - prev))[0]
        target.append(pick)
        prev = pick
    # fill gaps with the last known position (or the next one at the start)
    filled: list[float] = []
    last = next(t for t in target if t is not None)
    for t in target:
        last = t if t is not None else last
        filled.append(last)
    step = (times[1] - times[0]) if n > 1 else 0.5
    hold = max(1, round(HOLD_SECONDS / step))
    shots = [(0.0, float(np.median(filled[: min(n, hold * 2)])))]
    i = 0
    while i < n:
        cur = shots[-1][1]
        window = filled[i : i + hold]
        if len(window) == hold and all(abs(v - cur) > MOVE_THRESHOLD for v in window):
            new = float(np.median(filled[i : i + hold * 2]))
            shots.append((max(0.0, times[i] - clip_start - step / 2), new))
            i += hold
        else:
            i += 1
    shots = [(round(t, 3), round(x, 4)) for t, x in shots]
    centre = float(np.median(filled))
    return Plan("track", shots, share, centre)


def plan(src, info, start: float, end: float, fps: float = 2.0) -> Plan:
    from . import media

    if not info.has_video:
        return Plan("fit", [], 0.0, 0.5)
    times, arr = media.frames(src, info, start, end - start, fps=fps)
    faces = [find_faces(f) for f in arr]
    return track(times, faces, start)
