"""Kazakhstan BIN/IIN (12-digit business or personal ID) check digit.

Digits 1-11 times weights 1..11, sum mod 11. If that is 10, use weights 3,4,5,6,7,8,9,10,11,1,2 instead;
if it is 10 again the number is invalid. The result must equal the 12th digit.
"""

from __future__ import annotations

W1 = list(range(1, 12))
W2 = [3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2]


def check_digit(first11: str) -> int | None:
    d = [int(c) for c in first11]
    c = sum(a * b for a, b in zip(d, W1, strict=True)) % 11
    if c == 10:
        c = sum(a * b for a, b in zip(d, W2, strict=True)) % 11
        if c == 10:
            return None
    return c


def valid(number: str) -> bool:
    if len(number) != 12 or not number.isdigit():
        return False
    c = check_digit(number[:11])
    return c is not None and c == int(number[11])


def make(first11: str) -> str | None:
    """Complete 11 digits into a valid BIN, or None if no check digit exists for them."""
    c = check_digit(first11)
    return None if c is None else first11 + str(c)
