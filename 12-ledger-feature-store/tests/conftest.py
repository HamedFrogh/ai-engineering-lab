import pytest

from ledger.simulate import simulate


@pytest.fixture(scope="session")
def world():
    return simulate(n_customers=400, seed=5)
