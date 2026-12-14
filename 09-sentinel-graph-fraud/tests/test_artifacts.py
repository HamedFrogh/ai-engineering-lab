"""The committed report and the serving model: gates hold, and new accounts are scored by their links."""

import json

import numpy as np
import pytest

from sentinel import report
from sentinel.scorer import ARTIFACTS, Scorer


def test_committed_report_passes_its_gates():
    rep = json.loads((ARTIFACTS / "report.json").read_text())
    assert report.check(rep) == []


@pytest.fixture(scope="module")
def scorer():
    return Scorer()


def test_new_account_is_judged_by_who_it_connects_to(scorer):
    w = scorer.split.world
    test = scorer.split.test
    ring_member = int(test[(w.is_fraud[test] == 1)][np.argmax(scorer.scores[test][w.is_fraud[test] == 1])])
    ring_device = int(w.device_edges[w.device_edges[:, 0] == ring_member, 1][0])
    normal = int(test[(w.is_fraud[test] == 0)][np.argmin(scorer.scores[test][w.is_fraud[test] == 0])])
    normal_device = int(w.device_edges[w.device_edges[:, 0] == normal, 1][0])
    quiet = {
        "account_age_days": 1,
        "n_devices": 1,
        "transfers_out": 2,
        "transfers_in": 2,
        "mean_amount": 30,
        "max_amount": 60,
        "night_share": 0.2,
        "counterparties": 2,
        "in_out_ratio": 1,
        "phone_verified": 1,
    }
    bad = scorer.add_account(quiet, [ring_device], 0, [{"from": w.n, "to": ring_member, "amount": 30.0}])
    good = scorer.add_account(quiet, [normal_device], 0, [{"from": w.n, "to": normal, "amount": 30.0}])
    assert bad["score"] > good["score"]
    assert ring_member in [d["account"] for d in bad["shared_device_with"]]
