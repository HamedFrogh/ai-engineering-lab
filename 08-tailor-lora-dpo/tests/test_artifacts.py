"""The shipped adapters and report: they load, they solve their tasks, and the gates hold."""

import json

import pytest

from tailor import lora as L
from tailor import tasks as T
from tailor.experiments import ADAPTERS, ARTIFACTS, base_model, test_sets
from tailor.report import check
from tailor.train import exact_match


def test_tasks_are_well_formed():
    tr, te = T.words()
    assert not set(tr) & set(te)
    assert T.answer("upper", "night") == "NIGHT"
    assert T.answer("reverse", "night") == "thgin"
    assert T.answer("drop", "night") == "nght"


@pytest.mark.parametrize("task", T.TASKS)
def test_shipped_adapter_solves_unseen_words(task):
    m = base_model()
    ad, lc, meta = L.load_adapter(ADAPTERS / f"{task}.npz")
    assert meta["task"] == task
    ex = test_sets()[task][:40]
    assert exact_match(m.params, m, ex) < 0.1
    assert exact_match(L.merge(m.params, ad, lc), m, ex) >= 0.85


def test_committed_report_passes_its_gates():
    rep = json.loads((ARTIFACTS / "report.json").read_text())
    assert check(rep) == []
