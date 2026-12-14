import pytest
from conftest import event

from conduit.schema import V2, IncompatibleSchema, Registry
from conduit.windows import assign


def test_assign_tumbling_and_hopping():
    assert assign(61_000, 60_000, 60_000) == [60_000]
    assert assign(59_999, 60_000, 60_000) == [0]
    starts = assign(250_000, 300_000, 60_000)
    assert len(starts) == 5
    assert all(s <= 250_000 < s + 300_000 for s in starts)


def test_v1_is_upcast_and_currency_converted():
    reg = Registry()
    ev, reason = reg.decode(event(1, 5, kind="purchase", amount=1000))
    assert reason == "" and ev.usd_cents == 1000
    ev, _ = reg.decode(event(2, 5, kind="purchase", amount=1000, schema=2, currency="GBP"))
    assert ev.usd_cents == 1270


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"ts": "yesterday"}, "must be an integer"),
        ({"amount_cents": -1}, ">= 0"),
        ({"kind": "refund"}, "unknown value"),
        ({"schema": 9}, "unknown schema version"),
        ({"schema": 2, "currency": "JPY"}, "unknown currency"),
        ({"region": "mars"}, "unknown value"),
    ],
)
def test_bad_records_get_a_reason(change, reason):
    ev, why = Registry().decode(event(1, 5) | change)
    assert ev is None and reason in why


def test_missing_field_and_non_objects():
    raw = event(1, 5)
    del raw["user"]
    assert "missing field 'user'" in Registry().decode(raw)[1]
    assert Registry().decode(["not", "a", "dict"])[0] is None


def test_full_compatibility():
    reg = Registry()
    assert reg.register({**V2, "coupon": {"type": "str", "required": False, "default": ""}}) == 3
    with pytest.raises(IncompatibleSchema, match="region"):
        reg.register({k: v for k, v in V2.items() if k != "region"})
    with pytest.raises(IncompatibleSchema, match="changes type"):
        reg.register({**V2, "ts": {"type": "str", "required": True}})
    with pytest.raises(IncompatibleSchema, match="drops allowed values"):
        reg.register({**V2, "kind": {"type": "enum", "values": ["view"], "required": True}})
