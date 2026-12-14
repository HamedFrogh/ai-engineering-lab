import numpy as np

from ledger.experiment import replay_online, split
from ledger.offline import OfflineStore


def test_served_values_equal_point_in_time_training_values(world):
    _, te = split(world)
    rows = te[:3_000]
    served, lat, _ = replay_online(world, rows)
    lab = world.labels
    pit = OfflineStore(world).features(lab["customer"][rows], lab["t"][rows], "pit")
    assert np.array_equal(served, pit)
    leaky = OfflineStore(world).features(lab["customer"][rows], lab["t"][rows], "event_time")
    assert not np.array_equal(served, leaky)
    assert len(lat) == len(rows)
