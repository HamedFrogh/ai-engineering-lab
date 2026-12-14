"""Integer arithmetic that matches the C engine bit for bit.

These are the gemmlowp / TFLite Micro requantization primitives. Every function works on int64 numpy
arrays and reproduces C semantics exactly: 64-bit products, division that truncates toward zero, and
arithmetic right shifts.
"""

from __future__ import annotations

import math

import numpy as np

INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1


def quantize_multiplier(real: float) -> tuple[int, int]:
    """Represent a positive real multiplier as (int32 mantissa in [2^30, 2^31), shift).

    ``shift`` follows TFLite: positive means shift left, negative means shift right.
    """
    if real <= 0:
        return 0, 0
    mantissa, exponent = math.frexp(real)
    q = round(mantissa * (1 << 31))
    if q == 1 << 31:
        q //= 2
        exponent += 1
    if exponent < -31:
        return 0, 0
    return int(q), int(exponent)


def multiplier_value(mult: int, shift: int) -> float:
    """The real number a (mantissa, shift) pair actually represents."""
    return mult / float(1 << 31) * (2.0**shift)


def _trunc_div(a: np.ndarray, d: int) -> np.ndarray:
    return np.where(a >= 0, a // d, -((-a) // d))


def saturating_rounding_doubling_high_mul(a: np.ndarray, b: int) -> np.ndarray:
    a = np.asarray(a, dtype=np.int64)
    ab = a * np.int64(b)
    nudge = np.where(ab >= 0, np.int64(1 << 30), np.int64(1 - (1 << 30)))
    out = _trunc_div(ab + nudge, 1 << 31)
    overflow = (a == INT32_MIN) & (b == INT32_MIN)
    return np.where(overflow, INT32_MAX, out).astype(np.int64)


def rounding_divide_by_pot(x: np.ndarray, exponent: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64)
    if exponent == 0:
        return x
    mask = (1 << exponent) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (x < 0).astype(np.int64)
    return (x >> exponent) + (remainder > threshold).astype(np.int64)


def requantize(acc: np.ndarray, mult: int, shift: int) -> np.ndarray:
    """acc * real_multiplier, rounded, in integer arithmetic only."""
    left = shift if shift > 0 else 0
    right = -shift if shift < 0 else 0
    acc = np.asarray(acc, dtype=np.int64) * (1 << left)
    return rounding_divide_by_pot(saturating_rounding_doubling_high_mul(acc, mult), right)


def rounded_div(x: np.ndarray, n: int) -> np.ndarray:
    """Integer division rounding half away from zero (matches the C helper)."""
    x = np.asarray(x, dtype=np.int64)
    return np.where(x >= 0, (x + n // 2) // n, -((-x + n // 2) // n))
