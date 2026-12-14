"""Per-model circuit breaker: stop sending traffic to a model that keeps failing, then probe it later."""

from __future__ import annotations

import threading

from .clock import Clock


class CircuitBreaker:
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

    def __init__(self, failure_threshold: int, cooldown_s: float, clock: Clock) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self.clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._probe_in_flight = False
        self._lock = threading.Lock()
        self.times_opened = 0

    @property
    def state(self) -> str:
        with self._lock:
            return self._state()

    def _state(self) -> str:
        if self._opened_at is None:
            return self.CLOSED
        if self.clock.time() - self._opened_at >= self.cooldown_s:
            return self.HALF_OPEN
        return self.OPEN

    def allow(self) -> bool:
        """Closed: yes. Open: no. Half-open: exactly one probe at a time."""
        with self._lock:
            state = self._state()
            if state == self.CLOSED:
                return True
            if state == self.HALF_OPEN and not self._probe_in_flight:
                self._probe_in_flight = True
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None
            self._probe_in_flight = False

    def record_failure(self) -> None:
        with self._lock:
            if self._probe_in_flight or self._state() == self.HALF_OPEN:
                # The probe failed: open again for a full cooldown.
                self._opened_at = self.clock.time()
                self._probe_in_flight = False
                self.times_opened += 1
                return
            self._failures += 1
            if self._failures >= self.failure_threshold and self._opened_at is None:
                self._opened_at = self.clock.time()
                self.times_opened += 1

    def release_probe(self) -> None:
        """A probe ended without telling us anything about health (e.g. a 429)."""
        with self._lock:
            self._probe_in_flight = False
