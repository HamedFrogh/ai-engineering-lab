"""Clocks. The gateway never calls time.time() directly, so the benchmark can run on virtual time."""

from __future__ import annotations

import threading
import time
from typing import Protocol


class Clock(Protocol):
    def time(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


class RealClock:
    def time(self) -> float:
        return time.time()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


class VirtualClock:
    """Simulated time. sleep() advances the clock instantly, so a 10-minute load test runs in a second."""

    def __init__(self, start: float = 1_796_083_200.0) -> None:  # 2026-12-01 00:00 UTC
        self._now = start
        self._lock = threading.Lock()

    def time(self) -> float:
        return self._now

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self._now += max(0.0, seconds)

    def advance_to(self, t: float) -> None:
        """Move forward to t (never backwards)."""
        with self._lock:
            self._now = max(self._now, t)

    def set(self, t: float) -> None:
        """Jump to t, even backwards.

        The benchmark runs requests one after another but wants each to start at its own arrival time,
        as concurrent requests would. Components that keep time-based state tolerate small jumps back.
        """
        with self._lock:
            self._now = t
