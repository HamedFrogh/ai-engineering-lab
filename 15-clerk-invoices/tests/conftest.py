from pathlib import Path

import pytest

CORPUS = Path(__file__).resolve().parents[1] / "corpus"


@pytest.fixture
def corpus():
    return CORPUS


def pdf(name: str) -> bytes:
    return (CORPUS / name).read_bytes()
