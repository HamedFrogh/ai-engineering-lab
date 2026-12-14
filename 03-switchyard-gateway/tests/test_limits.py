from __future__ import annotations

import pytest

from switchyard.breaker import CircuitBreaker
from switchyard.limits import BudgetTracker, RateLimiter, TokenBucket
from switchyard.types import GatewayError


def test_token_bucket_refills(clock):
    bucket = TokenBucket(capacity=2, rate=1, clock=clock)
    assert bucket.take(1) == 0 and bucket.take(1) == 0
    assert bucket.take(1) == pytest.approx(1.0)
    clock.sleep(1)
    assert bucket.take(1) == 0
    assert bucket.take(5) == float("inf")


def test_bucket_ignores_clock_going_backwards(clock):
    bucket = TokenBucket(capacity=1, rate=1, clock=clock)
    bucket.take(1)
    clock.set(clock.time() - 30)
    assert bucket.take(1) > 0


def test_rate_limiter_requests_and_tokens(clock):
    limiter = RateLimiter(clock)
    for _ in range(3):
        limiter.check("t", requests_per_minute=3, tokens_per_minute=1000, tokens=10)
    with pytest.raises(GatewayError) as exc:
        limiter.check("t", requests_per_minute=3, tokens_per_minute=1000, tokens=10)
    assert exc.value.status == 429 and exc.value.code == "rate_limit_requests"
    assert exc.value.retry_after == pytest.approx(20.0)
    limiter.check("other", 3, 1000, 10)  # tenants don't share buckets

    with pytest.raises(GatewayError) as exc:
        limiter.check("big", 10, 100, tokens=500)
    assert exc.value.status == 400  # can never fit, so retrying is pointless

    limiter.check("tok", 10, 100, tokens=90)
    with pytest.raises(GatewayError) as exc:
        limiter.check("tok", 10, 100, tokens=20)
    assert exc.value.code == "rate_limit_tokens"


def test_budget_reserve_settle_release(clock):
    budgets = BudgetTracker(clock)
    r1 = budgets.reserve("t", 0.6, budget=1.0)
    with pytest.raises(GatewayError) as exc:
        budgets.reserve("t", 0.6, budget=1.0)  # the first reservation still counts
    assert exc.value.status == 402
    budgets.settle(r1, 0.1)
    r2 = budgets.reserve("t", 0.6, budget=1.0)
    budgets.release(r2)
    assert budgets.spent_this_period("t") == pytest.approx(0.1)
    assert budgets.reserved[("t", budgets.period())] == pytest.approx(0.0)


def test_budget_resets_each_month(clock):
    budgets = BudgetTracker(clock)
    budgets.settle(budgets.reserve("t", 1.0, budget=1.0), 1.0)
    clock.sleep(32 * 86400)
    budgets.reserve("t", 1.0, budget=1.0)


def test_breaker_opens_half_opens_and_closes(clock):
    breaker = CircuitBreaker(failure_threshold=2, cooldown_s=10, clock=clock)
    breaker.record_failure()
    assert breaker.allow()
    breaker.record_failure()
    assert breaker.state == "open" and not breaker.allow()
    clock.sleep(10)
    assert breaker.state == "half_open"
    assert breaker.allow() and not breaker.allow()  # one probe at a time
    breaker.record_failure()  # probe failed
    assert breaker.state == "open"
    clock.sleep(10)
    assert breaker.allow()
    breaker.record_success()
    assert breaker.state == "closed" and breaker.times_opened == 2


def test_breaker_success_resets_failure_count(clock):
    breaker = CircuitBreaker(failure_threshold=2, cooldown_s=10, clock=clock)
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    assert breaker.state == "closed"
