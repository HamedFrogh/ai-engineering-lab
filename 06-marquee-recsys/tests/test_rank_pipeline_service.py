import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from marquee import pipeline
from marquee.cli import main
from marquee.rank import FEATURES, Context, Ranker, recommend
from marquee.service import create_app


@pytest.fixture(scope="module")
def quick(tmp_path_factory):
    out = tmp_path_factory.mktemp("quick")
    cfg = pipeline.Config(users=1500, items=600, ranker_users=800, ann_items=20_000, ann_queries=100, aa_splits=100)
    return pipeline.run(cfg, out, log=lambda *_: None), out


def test_quick_run_report_and_ranker_helps(quick):
    r, out = quick
    assert set(r["gates"]) == set(pipeline.GATES)
    assert r["offline"]["ALS + ranker"]["ndcg@10"] > r["offline"]["ALS"]["ndcg@10"]
    assert r["ranker_weights"]["covisit_with_last_5"] > 0  # recent watches matter
    assert json.loads((out / "report.json").read_text())["users"] == 1500


def test_context_and_ranker_roundtrip_without_pickle(quick, tmp_path):
    _, out = quick
    ctx = Context.load(out / "model.npz")
    ranker = Ranker.load(out / "ranker.npz")
    ctx.save(tmp_path / "m.npz")
    ctx2 = Context.load(tmp_path / "m.npz")
    p, p2 = ctx.profile(3), ctx2.profile(3)
    assert recommend(ctx, ranker, p, 10).tolist() == recommend(ctx2, ranker, p2, 10).tolist()
    feats = ctx.features(p, ctx.candidates(p))
    assert feats.shape[1] == len(FEATURES) and np.isfinite(feats).all()


def test_recommendations_never_repeat_watched_titles(quick):
    _, out = quick
    ctx = Context.load(out / "model.npz")
    ranker = Ranker.load(out / "ranker.npz")
    for u in range(0, ctx.n_users, 97):
        p = ctx.profile(u)
        recs = recommend(ctx, ranker, p, 20)
        assert len(set(recs.tolist())) == 20
        assert not set(recs.tolist()) & set(p.seen.tolist())


def test_shipped_artifacts_pass_every_gate():
    r = json.loads((pipeline.ARTIFACTS / "report.json").read_text())
    assert all(g["passed"] for g in r["gates"].values()), r["gates"]


def test_service_endpoints():
    client = TestClient(create_app())
    assert client.get("/healthz").json()["ok"]
    res = client.get("/v1/users/42/recommendations", params={"k": 5}).json()
    assert len(res["items"]) == 5 and res["reranked"]
    assert client.get("/v1/users/999999/recommendations").status_code == 404
    new = client.post("/v1/recommendations", json={"recent_items": [5, 17, 230], "k": 4}).json()
    assert len(new["items"]) == 4 and not {5, 17, 230} & {i["item"] for i in new["items"]}
    assert client.post("/v1/recommendations", json={"recent_items": [10**9]}).status_code == 422
    assert client.post("/v1/recommendations", json={"recent_items": []}).status_code == 422
    sim = client.get("/v1/items/5/similar", params={"k": 3}).json()
    assert len(sim["similar"]) == 3 and 5 not in {i["item"] for i in sim["similar"]}


def test_cli_recommend_and_info(capsys):
    assert main(["recommend", "--user", "42", "-k", "3"]) == 0
    assert "re-ranked" in capsys.readouterr().out
    assert main(["info"]) == 0
    assert "A/B lift" in capsys.readouterr().out
