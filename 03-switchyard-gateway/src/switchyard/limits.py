"""Per-tenant rate limits (token buckets) and monthly budgets (reserve, then settle)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from .clock import Clock
from .types import GatewayError


class TokenBucket:
    """Holds up to `capacity` units and refills at `rate` units per second."""

    def __init__(self, capacity: float, rate: float, clock: Clock) -> None:
        self.capacity = float(capacity)
        self.rate = float(rate)
        self.clock = clock
        self.level = float(capacity)
        self.updated = clock.time()

    def _refill(self) -> None:
        now = self.clock.time()
        if now > self.updated:  # never "un-refill" if the clock moves backwards
            self.level = min(self.capacity, self.level + (now - self.updated) * self.rate)
            self.updated = now

    def take(self, amount: float) -> float:
        """Take `amount` if available and return 0, otherwise return seconds until it would be."""
        self._refill()
        if amount > self.capacity:
            return float("inf")
        if self.level >= amount:
            self.level -= amount
            return 0.0
        return (amount - self.level) / self.rate if self.rate > 0 else float("inf")

    def give_back(self, amount: float) -> None:
        self.level = min(self.capacity, self.level + amount)


class RateLimiter:
    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self._buckets: dict[str, tuple[TokenBucket, TokenBucket]] = {}
        self._lock = threading.Lock()

    def check(self, tenant: str, requests_per_minute: int, tokens_per_minute: int, tokens: int) -> None:
        with self._lock:
            if tenant not in self._buckets:
                self._buckets[tenant] = (
                    TokenBucket(requests_per_minute, requests_per_minute / 60, self.clock),
                    TokenBucket(tokens_per_minute, tokens_per_minute / 60, self.clock),
                )
            requests, token_bucket = self._buckets[tenant]
            wait = requests.take(1)
            if wait:
                raise GatewayError(
                    429, "rate_limit_requests", f"over {requests_per_minute} requests per minute", retry_after=wait
                )
            wait = token_bucket.take(tokens)
            if wait:
                requests.give_back(1)
                if wait == float("inf"):
                    raise GatewayError(
                        400, "request_too_large", f"request needs ~{tokens} tokens, over the per-minute limit"
                    )
                raise GatewayError(
                    429, "rate_limit_tokens", f"over {tokens_per_minute} tokens per minute", retry_after=wait
                )


@dataclass
class Reservation:
    tenant: str
    period: str
    amount: float


class BudgetTracker:
    """Monthly spend per tenant.

    Before a call, the worst-case cost is reserved; afterwards the reservation is swapped for the real
    cost. Concurrent requests therefore can't jointly overspend a budget they each fit into alone.
    """

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.spent: dict[tuple[str, str], float] = {}
        self.reserved: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def period(self) -> str:
        return time.strftime("%Y-%m", time.gmtime(self.clock.time()))

    def reserve(self, tenant: str, amount: float, budget: float) -> Reservation:
        period = self.period()
        key = (tenant, period)
        with self._lock:
            committed = self.spent.get(key, 0.0) + self.reserved.get(key, 0.0)
            if committed + amount > budget:
                left = max(0.0, budget - committed)
                raise GatewayError(
                    402,
                    "budget_exceeded",
                    f"monthly budget of ${budget:.2f} would be exceeded (${left:.4f} left, request may cost "
                    f"up to ${amount:.4f})",
                )
            self.reserved[key] = self.reserved.get(key, 0.0) + amount
        return Reservation(tenant, period, amount)

    def settle(self, reservation: Reservation, actual: float) -> None:
        key = (reservation.tenant, reservation.period)
        with self._lock:
            self.reserved[key] = max(0.0, self.reserved.get(key, 0.0) - reservation.amount)
            self.spent[key] = self.spent.get(key, 0.0) + actual

    def release(self, reservation: Reservation) -> None:
        self.settle(reservation, 0.0)

    def spent_this_period(self, tenant: str) -> float:
        return self.spent.get((tenant, self.period()), 0.0)
