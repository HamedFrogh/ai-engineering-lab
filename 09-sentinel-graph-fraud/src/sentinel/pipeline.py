"""Train every detector on the same split and score them the same way.

Split by time, like production: accounts that joined before day 84 (with the labels known by then) train
the models; accounts that joined later, including whole rings never seen before, are the test set. Some
fraud is not reported yet when a model trains, so 15% of training fraud is labelled as ordinary.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier

from . import graph as G
from . import metrics as M
from . import sage as S
from .simulate import World, simulate

CUTOFF_DAY = 84
UNREPORTED = 0.15
REVIEW_BUDGET = 150  # accounts analysts can review from the test period


@dataclass
class Split:
    world: World
    y_true: np.ndarray
    y_train: np.ndarray  # what the training labels say (some fraud not reported yet)
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    rel: dict = field(default_factory=dict)
    ops: dict = field(default_factory=dict)


def make_split(seed: int = 0, **sim_kw) -> Split:
    w = simulate(seed=seed, **sim_kw)
    rng = np.random.default_rng(seed + 1)
    past = np.where(w.created < CUTOFF_DAY)[0]
    test = np.where(w.created >= CUTOFF_DAY)[0]
    perm = rng.permutation(past)
    val, train = perm[: len(perm) // 5], perm[len(perm) // 5 :]
    y_train = w.is_fraud.copy()
    hidden = rng.random(w.n) < UNREPORTED
    y_train[(w.is_fraud == 1) & hidden] = 0
    rel = G.relations(w)
    ops = {k: G.mean_operator(v) for k, v in rel.items()}
    return Split(w, w.is_fraud, y_train, train, val, test, rel, ops)


def propagate(x: np.ndarray, ops: dict, hops: int = 2) -> np.ndarray:
    """Neighbour averages of the features, per relation and hop (SIGN, Frasca et al. 2020)."""
    out, frontier = [x], {r: x for r in ops}
    for _ in range(hops):
        frontier = {r: ops[r] @ frontier[r] for r in ops}
        out += list(frontier.values())
    return np.hstack(out)


def _gbm(x: np.ndarray, s: Split, seed: int = 0) -> np.ndarray:
    fit = np.concatenate([s.train, s.val])
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed)
    m.fit(x[fit], s.y_train[fit])
    return m.predict_proba(x)[:, 1]


def rule_score(s: Split) -> np.ndarray:
    """The classic rule: many accounts on one device, or signing up in a burst with device-mates."""
    gf, names = G.graph_features(s.world, s.rel)
    return gf[:, names.index("device_neighbours")] + 2 * gf[:, names.index("device_signup_burst")]


def run_all(s: Split, cfg: S.SageConfig | None = None, log=None) -> dict:
    cfg = cfg or S.SageConfig()
    w = s.world
    x = G.node_features(w, s.train)
    gf, _ = G.graph_features(w, s.rel)
    scores, seconds = {}, {}

    def timed(name, fn):
        t0 = time.perf_counter()
        scores[name] = fn()
        seconds[name] = time.perf_counter() - t0
        if log:
            log(f"{name}: {seconds[name]:.1f}s")

    timed("rule", lambda: rule_score(s))
    timed("gbm_tabular", lambda: _gbm(w.X, s))
    timed("gbm_graph_features", lambda: _gbm(np.hstack([w.X, gf]), s))
    timed("gbm_propagated", lambda: _gbm(np.hstack([propagate(x, s.ops), gf]), s))
    params = {}

    def sage():
        p, info = S.train_best(x, s.ops, s.y_train, s.train, s.val, cfg)
        params.update(p=p, info=info)
        return S.predict(p, s.ops, x, cfg)

    timed("graphsage", sage)
    r1 = _rank(scores["graphsage"])
    r2 = _rank(scores["gbm_propagated"])
    scores["ensemble"] = (r1 + r2) / 2
    seconds["ensemble"] = 0.0
    return {"scores": scores, "seconds": seconds, "sage": params, "x": x}


def _rank(v: np.ndarray) -> np.ndarray:
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(len(v))
    return r / len(v)


def evaluate(s: Split, score: np.ndarray, budget: int = REVIEW_BUDGET) -> dict:
    t = s.test
    y, sc = s.y_true[t], score[t]
    camo = s.world.camouflaged[t] == 1
    keep = (y == 0) | camo
    rings = s.world.ring[t]
    top = t[np.argsort(-sc, kind="stable")[:budget]]
    caught_rings = set(s.world.ring[top][s.world.ring[top] >= 0])
    test_rings = set(rings[rings >= 0])
    return {
        "pr_auc": M.pr_auc(y, sc),
        "recall_at_1pct_fpr": M.recall_at_fpr(y, sc, 0.01),
        "camouflaged_recall_at_1pct_fpr": M.recall_at_fpr(y[keep], sc[keep], 0.01),
        "recall_in_review_budget": M.recall_at_review_budget(y, sc, budget),
        "precision_in_review_budget": float(s.y_true[top].mean()),
        "rings_touched_in_budget": len(caught_rings) / max(1, len(test_rings)),
    }


def flagged_rings(s: Split, score: np.ndarray, budget: int = REVIEW_BUDGET) -> list[list[int]]:
    """Group the top-scored test accounts into suspected rings: connected parts of the flagged subgraph."""
    top = s.test[np.argsort(-score[s.test], kind="stable")[:budget]]
    a = (s.rel["device"] + s.rel["transfer"])[top][:, top]
    n, lab = sp.csgraph.connected_components(a, directed=False)
    groups = [top[lab == i].tolist() for i in range(n)]
    return sorted(groups, key=len, reverse=True)
