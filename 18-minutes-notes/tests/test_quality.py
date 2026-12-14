"""The same gates CI runs at full size, on a small sample so the test suite stays quick."""

import pytest

from minutes import audio, evaluation, loadtest, report


def test_summary_gates_on_a_small_sample():
    result = evaluation.run(n=60)
    assert evaluation.failures(result) == []


@pytest.mark.skipif(not audio.available(), reason="ffmpeg is not installed")
def test_load_test_gates_with_a_few_people():
    result = loadtest.run(users=3, workers=2)
    assert report.load_failures(result) == []
