import pytest

from conduit.log import Log


def event(i, ts, user="u1", region="eu-west", kind="view", amount=0, **extra):
    return {
        "event_id": f"x{i}",
        "user": user,
        "kind": kind,
        "amount_cents": amount,
        "ts": ts,
        "region": region,
        "schema": 1,
        **extra,
    }


@pytest.fixture
def one_partition(tmp_path):
    return Log(tmp_path / "log", partitions=1)
