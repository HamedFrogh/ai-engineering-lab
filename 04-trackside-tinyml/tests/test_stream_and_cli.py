import json

import numpy as np

from trackside import cli
from trackside.signals import CLASSES, Event
from trackside.stream import EventScore, debounce, score

T, Q = CLASSES.index("train"), CLASSES.index("quiet")


def test_debounce_ignores_single_flickers_and_clears_after_quiet():
    preds = np.array([Q, T, Q, Q, Q, T, T, T, T, Q, T, T, Q, Q, Q, Q, Q])
    t = np.arange(len(preds)) * 0.25 + 1.0
    events = debounce(preds, t)
    assert len(events) == 1
    assert events[0].start_s == t[7]  # third train vote in the last four windows
    assert events[0].end_s == t[15]  # fourth non-train window in a row


def test_score_counts_hits_false_alarms_and_latency():
    from trackside.stream import Detection

    truth = [Event("train", 10.0, 20.0), Event("vehicle", 30.0, 33.0), Event("train", 50.0, 60.0)]
    dets = [Detection(11.5, 21.0), Detection(31.0, 32.0)]
    s = score(truth, dets, 3600, EventScore())
    assert (s.true_trains, s.detected, s.false_alarms) == (2, 1, 1)
    assert s.recall == 0.5 and s.false_alarms_per_hour == 1.0 and s.median_latency_s == 1.5


def test_demo_runs_on_shipped_model(capsys):
    assert cli.main(["demo", "--python", "--seconds", "75"]) == 0
    out = capsys.readouterr().out
    assert "train alarms" in out and "raised" in out


def test_quick_build_writes_a_report(tmp_path):
    assert cli.main(["build", "--quick", "--out", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["c_logit_parity"] == 1.0
    assert set(report["gates"]) >= {"c_parity_min", "flash_bytes_max", "train_event_recall_min"}
    assert (tmp_path / "c" / "model_data.c").exists()
