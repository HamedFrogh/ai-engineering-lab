import numpy as np
import pytest

from marquee import metrics
from marquee.retrieval import ALS, ItemKNN, Popularity, interactions, top_k
from marquee.world import make_world, simulate_history, split_by_time


@pytest.fixture(scope="module")
def small():
    w = make_world(n_users=600, n_items=300, seed=3)
    s = split_by_time(simulate_history(w, seed=4))
    return w, s


def test_split_holds_out_each_users_latest_watches(small):
    w, s = small
    for u in range(0, w.n_users, 37):
        train_t = s.train.times[s.train.users == u]
        test_t = s.test.times[s.test.users == u]
        val_t = s.val.times[s.val.users == u]
        assert len(test_t) == 2 and len(val_t) == 2
        assert train_t.max() < val_t.min() <= val_t.max() < test_t.min()
    # nobody watches the same title twice
    pairs = set(zip(s.train.users.tolist(), s.train.items.tolist(), strict=True))
    assert len(pairs) == len(s.train.users)


def test_history_is_deterministic():
    a = simulate_history(make_world(200, 100, seed=1), seed=2)
    b = simulate_history(make_world(200, 100, seed=1), seed=2)
    assert np.array_equal(a.items, b.items)


def test_click_model_has_position_bias(small):
    w, _ = small
    users = np.arange(50)
    slate = np.tile(np.arange(10), (50, 1))
    p = w.click_probs(users, slate)
    p_rev = w.click_probs(users, slate[:, ::-1])
    assert (p >= 0).all() and (p <= 1).all()
    assert p[:, 0].mean() > p_rev[:, -1].mean() * 1.5  # same item, worse position, fewer clicks


def test_top_k_excludes_seen():
    scores = np.array([[5.0, 4.0, 3.0, 2.0]])
    from scipy import sparse

    seen = sparse.csr_matrix(np.array([[1, 0, 1, 0]]))
    assert top_k(scores, 2, seen).tolist() == [[1, 3]]


def test_retrievers_rank_as_expected(small):
    w, s = small
    x = interactions(s.train, w.n_users, w.n_items)
    truth = metrics.truth_sets(s.val.users, s.val.items, w.n_users)
    users = np.arange(w.n_users)
    ndcg = {}
    for name, m in {
        "pop": Popularity.fit(x),
        "knn": ItemKNN.fit(x),
        "als": ALS.fit(x, factors=16, alpha=5, reg=1),
    }.items():
        ndcg[name] = metrics.ndcg_at_k(top_k(m.score(users), 10, x), truth, 10)
    assert ndcg["als"] > 1.5 * ndcg["pop"]
    assert ndcg["knn"] > 1.5 * ndcg["pop"]


def test_als_fold_in_is_the_exact_user_update(small):
    from marquee.retrieval import _als_step

    w, s = small
    x = interactions(s.train, w.n_users, w.n_items)
    als = ALS.fit(x, factors=16, alpha=5, reg=1, iters=10)
    u = 5
    items = x.indices[x.indptr[u] : x.indptr[u + 1]].tolist()
    expected = _als_step(x[u : u + 1], als.item_f.astype(np.float64), als.alpha, als.reg)[0]
    np.testing.assert_allclose(als.fold_in(items), expected, rtol=1e-4, atol=1e-5)
    # and it is close to the trained vector (which saw slightly older item factors)
    assert np.corrcoef(als.fold_in(items), als.user_f[u])[0, 1] > 0.98


def test_metrics_on_known_cases():
    truth = [{1, 2}]
    assert metrics.recall_at_k(np.array([[1, 2, 3]]), truth, 2) == 1.0
    assert metrics.ndcg_at_k(np.array([[1, 2, 3]]), truth, 3) == pytest.approx(1.0)
    assert metrics.ndcg_at_k(np.array([[3, 1, 2]]), truth, 3) < 1.0
    assert metrics.coverage(np.array([[0, 1], [1, 2]]), 10, 2) == 0.3
