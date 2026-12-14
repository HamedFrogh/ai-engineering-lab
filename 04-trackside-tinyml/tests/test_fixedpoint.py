import numpy as np
import pytest

from trackside.fixedpoint import (
    multiplier_value,
    quantize_multiplier,
    requantize,
    rounded_div,
    rounding_divide_by_pot,
    saturating_rounding_doubling_high_mul,
)


def c_srdhm(a: int, b: int) -> int:
    """Straight transcription of the C function with Python ints."""
    if a == b == -(2**31):
        return 2**31 - 1
    ab = a * b
    nudge = (1 << 30) if ab >= 0 else 1 - (1 << 30)
    v = ab + nudge
    return int(v / (1 << 31)) if v >= 0 else -int((-v) // (1 << 31))


def c_rdbpot(x: int, e: int) -> int:
    mask = (1 << e) - 1
    rem = x & mask
    thr = (mask >> 1) + (1 if x < 0 else 0)
    return (x >> e) + (1 if rem > thr else 0)


@pytest.mark.parametrize("real", [1e-6, 0.0123, 0.25, 0.5, 0.99999, 1.0, 1.7, 3.0])
def test_quantize_multiplier_round_trips(real):
    mult, shift = quantize_multiplier(real)
    assert 2**30 <= mult < 2**31
    assert multiplier_value(mult, shift) == pytest.approx(real, rel=1e-9)


def test_primitives_match_c_semantics():
    rng = np.random.default_rng(0)
    a = rng.integers(-(2**31), 2**31, size=2000)
    for b in (1 << 30, 1159602885, 2**31 - 1, -(2**31)):
        got = saturating_rounding_doubling_high_mul(a, b)
        assert got.tolist() == [c_srdhm(int(x), b) for x in a]
    x = rng.integers(-(2**31), 2**31, size=2000)
    for e in (0, 1, 5, 17, 31):
        assert rounding_divide_by_pot(x, e).tolist() == [c_rdbpot(int(v), e) if e else int(v) for v in x]


def test_requantize_is_close_to_real_multiplication():
    rng = np.random.default_rng(1)
    acc = rng.integers(-(2**20), 2**20, size=5000)
    real = 0.000731
    mult, shift = quantize_multiplier(real)
    err = np.abs(requantize(acc, mult, shift) - acc * real)
    # Two rounding steps (high multiply, then shift) can each add half a unit.
    assert err.max() <= 1.0
    assert err.mean() < 0.3


def test_rounded_div_rounds_half_away_from_zero():
    assert rounded_div(np.array([5, -5, 4, -4, 6, -6]), 4).tolist() == [1, -1, 1, -1, 2, -2]
