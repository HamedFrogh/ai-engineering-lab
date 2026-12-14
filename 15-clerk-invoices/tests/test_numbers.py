from datetime import date
from decimal import Decimal

import pytest

from clerk.bin import make, valid
from clerk.numbers import parse_amount, parse_date


@pytest.mark.parametrize(
    "text,want",
    [
        ("1 234 567,89", "1234567.89"),
        ("1,234,567.89", "1234567.89"),
        ("1.234,50", "1234.50"),
        ("1,234", "1234"),
        ("1,23", "1.23"),
        ("42", "42"),
        ("₸2,450", "2450"),
        ("€300.00", "300.00"),
    ],
)
def test_amounts(text, want):
    assert parse_amount(text) == Decimal(want)


@pytest.mark.parametrize(
    "text,want",
    [
        ("14.12.2026", date(2026, 12, 14)),
        ("2026-12-14", date(2026, 12, 14)),
        ("14 декабря 2026 г.", date(2026, 12, 14)),
        ("2026 жылғы 14 желтоқсан", date(2026, 12, 14)),
        ("December 14, 2026", date(2026, 12, 14)),
        ("14 Dec 2026", date(2026, 12, 14)),
        ("1 мая 2026", date(2026, 5, 1)),
        ("31.02.2026", None),
    ],
)
def test_dates(text, want):
    assert parse_date(text) == want


def test_bin_check_digit():
    b = make("12345678901")
    assert b == "123456789013" and valid(b)
    assert not valid(b[:11] + str((int(b[11]) + 1) % 10))
    assert not valid("1234") and not valid("12345678901x")
