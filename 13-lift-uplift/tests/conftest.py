import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

from lift.simulate import experiment


@pytest.fixture(scope="session")
def pilot():
    return experiment(16_000, np.random.default_rng(5))
