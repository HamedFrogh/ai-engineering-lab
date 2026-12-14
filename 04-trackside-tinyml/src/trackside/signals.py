"""Synthetic 3-axis accelerometer data for a sensor mounted next to a railway track.

The generator models what an MPU-6050-class sensor (int16 counts, +/-4 g range) sees in one-second
windows sampled at 128 Hz. Four classes:

- ``quiet``: sensor noise, a little mains hum and slow drift.
- ``train``: a passing train. Broadband rumble plus periodic wheel-axle impacts that come in bogie
  pairs, at a rate set by the train's speed, with rail ringing after each impact.
- ``vehicle``: a heavy road vehicle nearby. Low-frequency rumble with a slow envelope and no
  periodic impacts.
- ``work``: track maintenance (hammering). A few strong, irregular impacts with fast high-frequency
  ringing.

Every window gets a random sensor orientation, mounting gain, DC bias (gravity on one axis) and noise,
so the model can't learn shortcuts like "axis 2 is loud". The data is synthetic: it is a stand-in for a
real labelled field recording, and the README says so.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CLASSES: tuple[str, ...] = ("quiet", "train", "vehicle", "work")
FS = 128  # samples per second
WINDOW = 128  # samples per window (one second)
AXES = 3
COUNTS_PER_G = 8192  # MPU-6050 at +/-4 g full scale
INT16_MIN, INT16_MAX = -32768, 32767


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def _ring(rng: np.random.Generator, n: int, freq: float, decay: float, fs: int = FS) -> np.ndarray:
    t = np.arange(n) / fs
    return np.exp(-decay * t) * np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi))


def _lowpass_noise(rng: np.random.Generator, n: int, cutoff_hz: float, fs: int = FS) -> np.ndarray:
    spec = np.fft.rfft(rng.normal(size=n))
    freqs = np.fft.rfftfreq(n, 1 / fs)
    spec *= 1.0 / (1.0 + (freqs / cutoff_hz) ** 4)
    out = np.fft.irfft(spec, n)
    return out / (out.std() + 1e-9)


def _bandpass_noise(rng: np.random.Generator, n: int, lo: float, hi: float, fs: int = FS) -> np.ndarray:
    spec = np.fft.rfft(rng.normal(size=n))
    freqs = np.fft.rfftfreq(n, 1 / fs)
    spec *= ((freqs >= lo) & (freqs <= hi)).astype(float)
    out = np.fft.irfft(spec, n)
    return out / (out.std() + 1e-9)


def _add_impact(sig: np.ndarray, start: int, ring: np.ndarray, direction: np.ndarray, amp: float) -> None:
    end = min(len(sig), start + len(ring))
    if start >= len(sig) or end <= 0:
        return
    seg = ring[max(0, -start) : end - start]
    sig[max(0, start) : end] += amp * seg[:, None] * direction[None, :]


def _unit(rng: np.random.Generator, spread: float = 0.5) -> np.ndarray:
    v = np.array([0.0, 0.0, 1.0]) + rng.normal(scale=spread, size=3)
    return v / np.linalg.norm(v)


def _quiet(rng: np.random.Generator, n: int) -> np.ndarray:
    sig = np.zeros((n, AXES))
    t = np.arange(n) / FS
    hum = rng.uniform(0.0, 0.004) * np.sin(2 * np.pi * rng.choice([50.0, 60.0]) * t)[:, None] * _unit(rng)[None, :]
    drift = rng.uniform(0.0, 0.01) * _lowpass_noise(rng, n, 0.5)[:, None] * _unit(rng)[None, :]
    return sig + hum + drift


def _train(rng: np.random.Generator, n: int, intensity: float | None = None) -> np.ndarray:
    level = intensity if intensity is not None else rng.uniform(0.25, 1.0)
    sig = np.zeros((n, AXES))
    rumble = _bandpass_noise(rng, n, 15.0, 45.0)
    sig += 0.05 * level * rumble[:, None] * _unit(rng)[None, :]
    speed = rng.uniform(12.0, 35.0)  # m/s
    axle_gap = rng.uniform(2.2, 2.8)  # metres between axles in a bogie
    bogie_gap = rng.uniform(12.0, 19.0)  # metres between bogie centres
    ring_f = rng.uniform(28.0, 45.0)
    ring = _ring(rng, 24, ring_f, rng.uniform(25.0, 45.0))
    direction = _unit(rng, 0.3)
    pos = -rng.uniform(0.0, bogie_gap)  # metres; impact when an axle passes 0
    impacts = []
    t_end = n / FS
    while True:
        for offset in (0.0, axle_gap):
            t_hit = (-(pos + offset)) / speed
            if 0 <= t_hit < t_end:
                impacts.append(t_hit)
        pos -= bogie_gap
        if -pos / speed > t_end + 1:
            break
    for t_hit in impacts:
        amp = level * rng.uniform(0.15, 0.3)
        _add_impact(sig, int(t_hit * FS), ring, direction + rng.normal(scale=0.1, size=3), amp)
    return sig


def _vehicle(rng: np.random.Generator, n: int) -> np.ndarray:
    level = rng.uniform(0.2, 1.0)
    t = np.arange(n) / FS
    center = rng.uniform(-0.3, 1.3)
    env = np.exp(-(((t - center) / rng.uniform(0.4, 1.2)) ** 2))
    rumble = _bandpass_noise(rng, n, 3.0, rng.uniform(10.0, 16.0))
    engine = np.sin(2 * np.pi * rng.uniform(18.0, 30.0) * t + rng.uniform(0, 6.3)) * rng.uniform(0.0, 0.3)
    s = 0.12 * level * env * (rumble + engine)
    sig = s[:, None] * _unit(rng)[None, :]
    if rng.random() < 0.3:  # a pothole or joint: one soft bump
        _add_impact(
            sig, int(rng.integers(0, n)), _ring(rng, 30, rng.uniform(6.0, 12.0), 10.0), _unit(rng), 0.08 * level
        )
    return sig


def _work(rng: np.random.Generator, n: int) -> np.ndarray:
    sig = np.zeros((n, AXES))
    hits = int(rng.integers(1, 4))
    ring_f = rng.uniform(42.0, 60.0)
    direction = _unit(rng, 0.4)
    for start in np.sort(rng.integers(-10, n - 5, size=hits)):
        ring = _ring(rng, 20, ring_f + rng.normal(scale=2.0), rng.uniform(40.0, 70.0))
        _add_impact(sig, int(start), ring, direction, rng.uniform(0.3, 1.2))
    return sig


_GENERATORS = {"quiet": _quiet, "train": _train, "vehicle": _vehicle, "work": _work}


def to_counts(sig_g: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply orientation, gain, gravity, noise and int16 sensor quantization."""
    rot = _random_rotation(rng)
    gain = rng.uniform(0.6, 1.6)
    gravity = rot @ np.array([0.0, 0.0, 1.0])
    noise = rng.normal(scale=rng.uniform(0.002, 0.006), size=sig_g.shape)
    bias = rng.normal(scale=0.02, size=3)
    g = gain * (sig_g @ rot.T) + gravity + bias + noise
    return np.clip(np.round(g * COUNTS_PER_G), INT16_MIN, INT16_MAX).astype(np.int16)


@dataclass
class Dataset:
    x: np.ndarray  # (N, WINDOW, AXES) int16 raw counts
    y: np.ndarray  # (N,) int64 class index


def make_dataset(n_per_class: int, seed: int) -> Dataset:
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for label, name in enumerate(CLASSES):
        gen = _GENERATORS[name]
        for _ in range(n_per_class):
            base = _quiet(rng, WINDOW) if name != "quiet" else np.zeros((WINDOW, AXES))
            xs.append(to_counts(base + gen(rng, WINDOW), rng))
            ys.append(label)
    order = rng.permutation(len(xs))
    return Dataset(np.stack(xs)[order], np.array(ys, dtype=np.int64)[order])


@dataclass
class Event:
    label: str
    start_s: float
    end_s: float


def make_stream(seconds: int, seed: int, events: list[Event] | None = None) -> tuple[np.ndarray, list[Event]]:
    """A continuous recording with labelled events, for the streaming detector.

    Returns raw int16 counts of shape (seconds * FS, AXES) and the ground-truth events.
    """
    rng = np.random.default_rng(seed)
    n = seconds * FS
    if events is None:
        events = []
        t = rng.uniform(3.0, 8.0)
        while t < seconds - 12:
            kind = rng.choice(["train", "vehicle", "work"], p=[0.5, 0.3, 0.2])
            dur = {"train": rng.uniform(6.0, 14.0), "vehicle": rng.uniform(2.0, 4.0), "work": rng.uniform(2.0, 5.0)}[
                str(kind)
            ]
            events.append(Event(str(kind), round(float(t), 2), round(float(t + dur), 2)))
            t += dur + rng.uniform(6.0, 15.0)
    sig = _quiet(rng, n)
    for ev in events:
        a, b = int(ev.start_s * FS), min(n, int(ev.end_s * FS))
        length = b - a
        if ev.label == "train":
            # A train approaches, passes, and leaves: ramp the intensity up and down.
            ramp = np.minimum(
                1.0, np.minimum(np.arange(length) / (1.5 * FS), (length - np.arange(length)) / (1.5 * FS))
            )
            body = np.concatenate([_train(rng, FS, intensity=1.0) for _ in range(length // FS + 1)])[:length]
            sig[a:b] += body * np.clip(ramp, 0.25, 1.0)[:, None]
        elif ev.label == "vehicle":
            sig[a:b] += np.concatenate([_vehicle(rng, FS) for _ in range(length // FS + 1)])[:length]
        else:
            sig[a:b] += np.concatenate([_work(rng, FS) for _ in range(length // FS + 1)])[:length]
    rot = _random_rotation(rng)
    g = rng.uniform(0.8, 1.3) * (sig @ rot.T) + rot @ np.array([0.0, 0.0, 1.0])
    g += rng.normal(scale=0.003, size=g.shape)
    return np.clip(np.round(g * COUNTS_PER_G), INT16_MIN, INT16_MAX).astype(np.int16), events
