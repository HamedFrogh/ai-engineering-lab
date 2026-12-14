from __future__ import annotations

import pytest

from switchyard.redact import redact


@pytest.mark.parametrize(
    "text, label",
    [
        ("mail jane.doe+work@example.co.uk now", "EMAIL"),
        ("call +7 705 225 1234", "PHONE"),
        ("call (555) 123-4567", "PHONE"),
        ("card 4111 1111 1111 1111", "CARD"),
        ("card 5500-0000-0000-0004", "CARD"),
        ("iban DE89 3704 0044 0532 0130 00", "IBAN"),
        ("key sk-proj-abcdefghijklmnop1234", "SECRET"),
        ("aws AKIAIOSFODNN7EXAMPLE", "SECRET"),
        ("host 192.168.1.20 is down", "IP"),
    ],
)
def test_redacts(text, label):
    cleaned, counts = redact(text)
    assert f"[{label}]" in cleaned
    assert counts[label] == 1


@pytest.mark.parametrize(
    "text",
    [
        "meeting on 2026-12-14 at 14:30",
        "it costs $1,250.00 for 3 seats",
        "order 1234567890123 shipped",  # bare digits: not a phone
        "card-like 4111 1111 1111 1112 fails the Luhn check",
        "room 12, floor 4, version 3.11",
        "the answer is 42",
    ],
)
def test_leaves_ordinary_text_alone(text):
    cleaned, counts = redact(text)
    assert cleaned == text
    assert not counts


def test_counts_several_items():
    cleaned, counts = redact("a@b.com, c@d.org and +44 20 7946 0958")
    assert counts == {"EMAIL": 2, "PHONE": 1}
    assert "b.com" not in cleaned
