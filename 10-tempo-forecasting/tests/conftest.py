import pytest

from tempo.forecaster import Forecaster
from tempo.simulate import simulate


@pytest.fixture(scope="session")
def small_panel():
    return simulate(n_stores=3, n_products=5, seed=1, days=420)


@pytest.fixture(scope="session")
def small_forecaster(small_panel):
    return Forecaster.fit(small_panel, every=14, max_iter=30)
