"""Second stage: gather candidates from every retriever, then re-rank them with a learned model.

ALS knows a user's long-run taste. It does not know that they binged three thrillers this week. The
ranker sees both, through features that are cheap to compute at request time, and learns how much
each matters from what users actually watched next. It is a logistic regression on standardised
features: it trains in a second, its weights are readable, and it saves as plain numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from .retrieval import ALS, ItemKNN, Popularity, interactions, top_k
from .world import GENRES, Log

FEATURES = [
    "als_score",
    "als_rank",
    "covisit_score",
    "covisit_rank",
    "log_popularity",
    "log_user_watches",
    "genre_share_all_time",
    "log_trending",
    "covisit_with_last_5",
    "covisit_with_last_1",
    "genre_share_last_5",
    "same_genre_as_last",
]
N_ALS, N_COVISIT, N_POPULAR = 100, 50, 20
RECENT = 5


@dataclass
class Profile:
    """Everything the ranker needs about one user, from their history alone."""

    als_vec: np.ndarray
    covisit: np.ndarray  # (n_items,) co-watch score
    seen: np.ndarray  # item ids already watched
    genre_share: np.ndarray  # (n_genres,)
    recent: np.ndarray  # last few item ids, oldest first


@dataclass
class Context:
    als: ALS
    knn: ItemKNN
    pop: Popularity
    item_genre: np.ndarray
    trending: np.ndarray
    x: sparse.csr_matrix
    recent: list[np.ndarray]

    @classmethod
    def build(cls, log: Log, n_users: int, n_items: int, item_genre: np.ndarray, als_params: dict | None = None):
        x = interactions(log, n_users, n_items)
        als = ALS.fit(x, **(als_params or {}))
        knn = ItemKNN.fit(x)
        pop = Popularity.fit(x)
        trending = np.bincount(log.items[log.times > 0.7], minlength=n_items).astype(np.float32)
        order = np.lexsort((log.times, log.users))
        lu, li = log.users[order], log.items[order]
        starts = np.searchsorted(lu, np.arange(n_users))
        ends = np.searchsorted(lu, np.arange(n_users), side="right")
        recent = [li[max(s, e - RECENT) : e] for s, e in zip(starts, ends, strict=True)]
        return cls(als, knn, pop, item_genre, trending, x, recent)

    @property
    def n_items(self) -> int:
        return len(self.item_genre)

    @property
    def n_users(self) -> int:
        return self.x.shape[0]

    def save(self, path: Path) -> None:
        """Everything as plain arrays in one .npz: no pickle, so loading can't run code."""
        lens = np.array([len(r) for r in self.recent])
        np.savez_compressed(
            path,
            user_f=self.als.user_f, item_f=self.als.item_f, alpha=self.als.alpha, reg=self.als.reg,
            sim_data=self.knn.sim.data, sim_indices=self.knn.sim.indices, sim_indptr=self.knn.sim.indptr,
            x_indices=self.x.indices, x_indptr=self.x.indptr, n_items=self.n_items,
            counts=self.pop.counts, item_genre=self.item_genre, trending=self.trending,
            recent=np.concatenate(self.recent) if len(self.recent) else np.zeros(0, np.int64), recent_lens=lens,
        )  # fmt: skip

    @classmethod
    def load(cls, path: Path) -> Context:
        d = np.load(path, allow_pickle=False)
        n_items = int(d["n_items"])
        x = sparse.csr_matrix(
            (np.ones(len(d["x_indices"]), np.float32), d["x_indices"], d["x_indptr"]),
            shape=(len(d["x_indptr"]) - 1, n_items),
        )
        sim = sparse.csr_matrix((d["sim_data"], d["sim_indices"], d["sim_indptr"]), shape=(n_items, n_items))
        als = ALS(d["user_f"], d["item_f"], float(d["alpha"]), float(d["reg"]))
        recent = np.split(d["recent"], np.cumsum(d["recent_lens"])[:-1])
        return cls(als, ItemKNN(sim, x), Popularity(d["counts"]), d["item_genre"], d["trending"], x, recent)

    def profile(self, u: int) -> Profile:
        seen = self.x.indices[self.x.indptr[u] : self.x.indptr[u + 1]]
        return self._profile(self.als.user_f[u], seen, self.recent[u])

    def profile_from_items(self, items: list[int]) -> Profile:
        """A user who isn't in the model: fold their watches into ALS (cold start)."""
        items = list(dict.fromkeys(items))
        return self._profile(self.als.fold_in(items), np.array(items, dtype=np.int64), np.array(items[-RECENT:]))

    def _profile(self, vec: np.ndarray, seen: np.ndarray, recent: np.ndarray) -> Profile:
        row = np.zeros(self.n_items, dtype=np.float32)
        row[seen] = 1
        covisit = np.asarray(self.knn.sim.T @ row).ravel()
        share = np.bincount(self.item_genre[seen], minlength=len(GENRES)).astype(np.float32)
        share /= max(1.0, share.sum())
        return Profile(vec, covisit, seen, share, recent)

    def candidates(self, p: Profile) -> np.ndarray:
        als = self.als.item_f @ p.als_vec
        mask = np.zeros(self.n_items, dtype=bool)
        mask[p.seen] = True
        a = top_k(np.where(mask, -np.inf, als)[None, :], N_ALS)[0]
        c = top_k(np.where(mask, -np.inf, p.covisit)[None, :], N_COVISIT)[0]
        pop = top_k(np.where(mask, -np.inf, self.pop.counts.astype(np.float32))[None, :], N_POPULAR)[0]
        return np.array(list(dict.fromkeys([*a, *c, *pop])), dtype=np.int64)

    def features(self, p: Profile, cand: np.ndarray) -> np.ndarray:
        als = self.als.item_f[cand] @ p.als_vec
        cov = p.covisit[cand]
        recent = p.recent if len(p.recent) else p.seen[-1:]
        sim_recent = self.knn.sim[recent][:, cand].toarray() if len(recent) else np.zeros((1, len(cand)))
        g = self.item_genre[cand]
        last_share = np.bincount(self.item_genre[recent], minlength=len(GENRES)) / max(1, len(recent))
        return np.column_stack(
            [
                als,
                _rank(als),
                cov,
                _rank(cov),
                np.log1p(self.pop.counts[cand]),
                np.full(len(cand), np.log1p(len(p.seen))),
                p.genre_share[g],
                np.log1p(self.trending[cand]),
                sim_recent.mean(axis=0),
                sim_recent[-1],
                last_share[g],
                (g == self.item_genre[recent[-1]]).astype(np.float32) if len(recent) else np.zeros(len(cand)),
            ]
        ).astype(np.float32)


def _rank(s: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(-s)).astype(np.float32)


@dataclass
class Ranker:
    mean: np.ndarray
    std: np.ndarray
    coef: np.ndarray
    intercept: float

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray) -> Ranker:
        from sklearn.linear_model import LogisticRegression

        mean, std = x.mean(axis=0), x.std(axis=0) + 1e-6
        lr = LogisticRegression(max_iter=3000)
        lr.fit((x - mean) / std, y)
        return cls(mean, std, lr.coef_[0], float(lr.intercept_[0]))

    def score(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std) @ self.coef + self.intercept

    def weights(self) -> dict[str, float]:
        return {name: round(float(w), 3) for name, w in zip(FEATURES, self.coef, strict=True)}

    def save(self, path: Path) -> None:
        np.savez(path, mean=self.mean, std=self.std, coef=self.coef, intercept=self.intercept, features=FEATURES)

    @classmethod
    def load(cls, path: Path) -> Ranker:
        d = np.load(path, allow_pickle=False)
        if [str(f) for f in d["features"]] != FEATURES:
            raise ValueError("ranker was trained with different features")
        return cls(d["mean"], d["std"], d["coef"], float(d["intercept"]))


def training_set(ctx: Context, users: np.ndarray, truth: list[set[int]]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for u in users:
        if not truth[u]:
            continue
        p = ctx.profile(int(u))
        cand = ctx.candidates(p)
        xs.append(ctx.features(p, cand))
        ys.append(np.array([int(i) in truth[u] for i in cand]))
    return np.vstack(xs), np.concatenate(ys)


def recommend(ctx: Context, ranker: Ranker | None, p: Profile, k: int) -> np.ndarray:
    """Top k for one user: re-ranked candidates, or ALS order if there is no ranker."""
    if ranker is None:
        als = ctx.als.item_f @ p.als_vec
        als[p.seen] = -np.inf
        return top_k(als[None, :], k)[0]
    cand = ctx.candidates(p)
    return cand[np.argsort(-ranker.score(ctx.features(p, cand)), kind="stable")[:k]]
