import random

import numpy as np
import pytest

from apprentice import cascade, data, student


def _sample(split, n, seed=0):
    return random.Random(seed).sample(list(data.load(split)), n)


@pytest.fixture(scope="module")
def trained():
    ex = _sample("train", 3000)
    model = student.train([e.text for e in ex], [e.label for e in ex])
    held = _sample("test", 600)
    return model, held


def test_student_learns_and_is_deterministic(trained):
    model, held = trained
    pred, _ = model.predict([e.text for e in held])
    acc = np.mean([p == e.label for p, e in zip(pred, held, strict=True)])
    assert acc > 0.7
    ex = _sample("train", 3000)
    again = student.train([e.text for e in ex], [e.label for e in ex])
    assert np.array_equal(again.coef, model.coef)


def test_unseen_intents_are_never_predicted():
    ex = [e for e in _sample("train", 2000) if e.label != "card_arrival"]
    model = student.train([e.text for e in ex], [e.label for e in ex])
    assert "card_arrival" not in model.known()
    pred, _ = model.predict(["my card hasn't arrived yet", "where is my card"])
    assert "card_arrival" not in pred


def test_temperature_scaling_reduces_calibration_error(trained):
    model, held = trained
    names = data.labels()
    y = np.array([names.index(e.label) for e in held])
    texts = [e.text for e in held]
    before = student.expected_calibration_error(model.proba(texts), y)
    cal = _sample("train", 600, seed=1)
    model.calibrate([e.text for e in cal], [e.label for e in cal])
    after = student.expected_calibration_error(model.proba(texts), y)
    assert after < before / 3


def test_save_load_roundtrip_without_pickle(trained, tmp_path):
    model, held = trained
    path = tmp_path / "s.npz"
    model.save(path)
    loaded = student.Student.load(path)
    texts = [e.text for e in held[:50]]
    assert loaded.predict(texts)[0] == model.predict(texts)[0]
    with np.load(path, allow_pickle=False) as d:
        assert d["coef"].dtype == np.float16


def test_ece_of_perfect_confident_predictions_is_zero():
    probs = np.eye(4)
    assert student.expected_calibration_error(probs, np.arange(4)) == pytest.approx(0.0)


def test_choose_threshold_matches_llm_accuracy():
    conf = np.array([0.99, 0.95, 0.9, 0.6, 0.5, 0.4])
    s_ok = np.array([1, 1, 1, 0, 1, 0], bool)
    t_ok = np.array([1, 1, 1, 1, 1, 1], bool)
    assert cascade.choose_threshold(conf, s_ok, t_ok) == pytest.approx(0.9)
    assert cascade.choose_threshold(conf, np.zeros(6, bool), t_ok) == 1.01  # never trust a useless student
    assert cascade.choose_threshold(conf, s_ok, t_ok, tolerance=0.2) == pytest.approx(0.5)


class FakeTeacher:
    name = "fake"

    def __init__(self):
        self.seen = []

    def label(self, texts):
        self.seen += texts
        return ["contactless_not_working"] * len(texts)


def test_cascade_escalates_only_unsure_messages(trained):
    model, _ = trained
    t = FakeTeacher()
    c = cascade.Cascade(model, t, threshold=0.5)
    texts = ["where is my new card? it's been two weeks", "zzz qqq"]
    _, conf = model.predict(texts)
    out = c.classify(texts)
    for d, cf in zip(out, conf, strict=True):
        assert d.source == ("student" if cf >= 0.5 else "teacher")
    assert t.seen == [d.text for d in out if d.source == "teacher"]
    s = c.stats.as_dict()
    assert s["requests"] == 2 and s["answered_by_student"] + s["escalated_to_llm"] == 2


def test_cascade_without_llm_marks_unsure(trained):
    model, _ = trained
    out = cascade.Cascade(model, None, threshold=1.01).classify(["anything"])
    assert out[0].source == "unsure"
