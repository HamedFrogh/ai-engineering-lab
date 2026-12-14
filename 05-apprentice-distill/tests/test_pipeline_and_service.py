import json

import pytest
from fastapi.testclient import TestClient

from apprentice import active, data, pipeline, student
from apprentice.cascade import Cascade
from apprentice.cli import main
from apprentice.service import create_app
from apprentice.teacher import SimulatedTeacher, neighbours


@pytest.fixture(scope="module")
def quick(tmp_path_factory):
    out = tmp_path_factory.mktemp("quick")
    cfg = pipeline.Config(pool=1500, val=400, budget=600, step=150, per_day=300)
    return pipeline.run(cfg, out, log=lambda *_: None), out


def test_quick_pipeline_report_is_complete(quick):
    r, out = quick
    assert (out / "student.npz").exists() and (out / "report.md").exists()
    assert json.loads((out / "report.json").read_text())["labels_bought"] == 600
    assert set(r["gates"]) == set(pipeline.GATES)
    assert 0.0 <= r["llm_calls_saved"] <= 1.0
    assert r["cascade_accuracy"] >= r["student_accuracy"]
    launch = [d for d in r["week"] if d["day"] >= r["config"]["drift_day"]]
    assert launch[0]["new_intent_rate"] > 0.05 and launch[0]["alert"]


def test_active_learning_picks_new_examples_each_round():
    ex = data.load("train")[::8]
    t = SimulatedTeacher({e.text: e.label for e in ex}, neighbours(data.load("train")))
    pool = [e.text for e in ex]
    _, curve, texts, _ = active.learn(pool, t, budget=300, step=100, strategy="uncertainty", evaluate=lambda m: 0.0)
    assert len(texts) == len(set(texts)) == 300
    assert [p.labels for p in curve] == [100, 200, 300]


def test_shipped_artifacts_pass_every_gate():
    r = json.loads((pipeline.ARTIFACTS / "report.json").read_text())
    assert all(g["passed"] for g in r["gates"].values()), r["gates"]
    student.Student.load(pipeline.ARTIFACTS / "student.npz")


def test_service_classify_and_stats():
    model = student.Student.load(pipeline.ARTIFACTS / "student.npz")
    client = TestClient(create_app(Cascade(model, None, pipeline.shipped_threshold())))
    assert client.get("/healthz").json()["llm"] is False
    res = client.post("/v1/classify", json={"texts": ["I was charged twice for one coffee", "hi"]}).json()
    assert res["results"][0]["label"] == "transaction_charged_twice"
    assert res["results"][0]["source"] == "student"
    assert res["results"][1]["source"] == "unsure"
    assert client.get("/v1/stats").json()["requests"] == 2
    assert client.post("/v1/classify", json={"texts": []}).status_code == 422
    assert client.post("/v1/classify", json={"texts": ["x" * 5000]}).status_code == 413


def test_service_reports_llm_failure_as_502():
    class Broken:
        name = "broken"

        def label(self, texts):
            raise ConnectionError("down")

    model = student.Student.load(pipeline.ARTIFACTS / "student.npz")
    client = TestClient(create_app(Cascade(model, Broken(), threshold=1.01)))
    assert client.post("/v1/classify", json={"texts": ["hello"]}).status_code == 502


def test_cli_classify_and_info(capsys):
    assert main(["classify", "my card payment was declined"]) == 0
    assert "declined_card_payment" in capsys.readouterr().out
    assert main(["info"]) == 0
    assert "cascade_accuracy" in capsys.readouterr().out
