import numpy as np

from marquee import ann, experiment
from marquee.world import make_world


def test_mips_augmentation_preserves_inner_product_order():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 8)).astype(np.float32) * rng.lognormal(0, 0.5, (200, 1)).astype(np.float32)
    q = rng.normal(size=8).astype(np.float32)
    max_norm = float(np.linalg.norm(x, axis=1).max())
    xa = ann._augment_items(x, max_norm, m=3)
    qa = np.zeros(xa.shape[1], dtype=np.float32)
    qa[:8] = q
    by_l2 = np.argsort(((xa - qa) ** 2).sum(1))[:10]
    by_ip = np.argsort(-(x @ q))[:10]
    assert by_l2.tolist() == by_ip.tolist()


def test_ivfpq_recall_scan_and_memory():
    items, queries = ann.synthetic_catalogue(20_000, dim=32, clusters=50, n_queries=100)
    idx = ann.IVFPQ.build(items, nlist=64, m=8)
    exact = ann.exact_top_k(items, queries, 10)
    found, scanned = idx.search(queries, 10, nprobe=8)
    assert ann.recall(found, exact) > 0.9
    assert scanned < 0.2
    assert idx.code_bytes() == 20_000 * 8
    assert sorted(np.concatenate(idx.lists).tolist()) == list(range(20_000))  # every item in exactly one cell


def test_ivfpq_handles_tiny_catalogues():
    items, queries = ann.synthetic_catalogue(300, dim=16, clusters=5, n_queries=5)
    idx = ann.IVFPQ.build(items, nlist=64, m=4)
    found, _ = idx.search(queries, 10, nprobe=1)
    assert found.shape == (5, 10)


def test_cuped_keeps_the_mean_and_cuts_variance():
    rng = np.random.default_rng(1)
    x = rng.normal(5, 2, 5000)
    y = 0.8 * x + rng.normal(0, 1, 5000)
    adj, theta = experiment.cuped(y, x)
    assert abs(theta - 0.8) < 0.05
    assert abs(adj.mean() - y.mean()) < 1e-9
    assert adj.var() < 0.3 * y.var()


def test_compare_detects_a_real_difference_and_not_a_fake_one():
    rng = np.random.default_rng(2)
    a = rng.poisson(2.0, 4000).astype(float)
    b = rng.poisson(2.2, 4000).astype(float)
    assert experiment.compare(a, b).p_value < 0.01
    c = rng.poisson(2.0, 4000).astype(float)
    r = experiment.compare(a, c)
    assert r.ci_low < 0 < r.ci_high or r.p_value > 0.01


def test_ab_test_on_the_world_prefers_better_slates():
    w = make_world(n_users=2000, n_items=300, seed=5)
    users = np.arange(w.n_users)
    util = w.utility(users)
    best = np.argsort(-util, axis=1)[:, :10]
    rng = np.random.default_rng(0)
    random_slates = np.stack([rng.choice(w.n_items, 10, replace=False) for _ in users])
    res = experiment.ab_test(w, random_slates, best, seed=1)
    assert res["cuped"]["lift"] > 0.2 and res["cuped"]["p_value"] < 0.001
    aa = experiment.aa_false_positive_rate(w, random_slates, splits=200, seed=2)
    assert aa["plain"] < 0.1 and aa["cuped"] < 0.1
