"""Kill the processor mid-run under each guarantee and compare with a run that never crashed."""

import pytest

from conduit.bench import accounting, batch_truth
from conduit.log import Log
from conduit.processor import Config, Processor, SimulatedCrash
from conduit.simulate import simulate
from conduit.sink import Sink


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("w")
    simulate(root / "log", n_events=6_000, n_users=400, seed=3)
    clean = Sink(root / "clean.db")
    Processor(Log(root / "log"), clean, Config(batch_size=100)).run()
    return root, clean.windows(), batch_truth(Log(root / "log"))


def crashy_run(root, mode, schedule=(4, 7, 3, 9, 5)):
    db = root / f"{mode}-{len(schedule)}.db"
    for crash_at in [*schedule, None]:
        count = [0]

        def hook(phase, crash_at=crash_at, count=count):
            count[0] += 1
            if crash_at and count[0] >= crash_at:
                raise SimulatedCrash

        sink = Sink(db)
        proc = Processor(Log(root / "log"), sink, Config(mode=mode, batch_size=100), hook=hook)
        try:
            proc.run()
        except SimulatedCrash:
            sink.abandon()
            continue
        assert crash_at is None
        return sink
    raise AssertionError("unreachable")


def test_exactly_once_matches_the_uncrashed_run(world):
    root, clean_rows, truth = world
    sink = crashy_run(root, "exactly_once")
    assert sink.windows() == clean_rows
    acc = accounting(sink, truth)
    assert acc["mismatched_windows"] == 0 and acc["event_error"] == 0


@pytest.mark.parametrize("mode", ["at_most_once", "at_least_once"])
def test_weaker_guarantees_are_exact_when_nothing_crashes(world, mode):
    root, _, truth = world
    assert accounting(crashy_run(root, mode, schedule=()), truth)["mismatched_windows"] == 0


def test_at_least_once_double_counts(world):
    root, _, truth = world
    assert accounting(crashy_run(root, "at_least_once"), truth)["event_error"] > 0


def test_at_most_once_loses_events(world):
    root, _, truth = world
    assert accounting(crashy_run(root, "at_most_once"), truth)["event_error"] < 0


def test_uncrashed_run_accounts_for_every_event(world):
    root, _, truth = world
    acc = accounting(Sink(root / "clean.db"), truth)
    assert acc["mismatched_windows"] == 0 and acc["distinct_users_wrong"] == 0
