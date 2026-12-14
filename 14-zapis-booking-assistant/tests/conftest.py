from datetime import datetime

import pytest

from zapis.config import load
from zapis.dialog import Dialog
from zapis.engine import Engine

NOW = datetime(2026, 12, 14, 9, 0)  # Monday


@pytest.fixture
def biz():
    return load()


@pytest.fixture
def engine(biz):
    return Engine(biz)


@pytest.fixture
def dialog(engine):
    return Dialog(engine, extractor=None)
