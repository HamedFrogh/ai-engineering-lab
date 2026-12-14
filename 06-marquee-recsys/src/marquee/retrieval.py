"""Candidate generators: popularity, item-to-item co-watch, and implicit-feedback ALS."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .world import Log


def interactions(log: Log, n_users: int, n_items: int) -> sparse.csr_matrix:
    data = np.ones(len(log.users), dtype=np.float32)
    m = sparse.csr_matrix((data, (log.users, log.items)), shape=(n_users, n_items))
    m.data[:] = 1.0
    return m


def top_k(scores: np.ndarray, k: int, seen: sparse.csr_matrix | None = None, users: np.ndarray | None = None):
    """Top-k item ids per row, excluding items the user has already watched."""
    s = scores.astype(np.float32, copy=True)
    if seen is not None:
        rows = seen[users] if users is not None else seen
        r, c = rows.nonzero()
        s[r, c] = -np.inf
    k = min(k, s.shape[1])
    idx = np.argpartition(-s, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(s, idx, 1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(idx, order, 1)


@dataclass
class Popularity:
    counts: np.ndarray

    @classmethod
    def fit(cls, x: sparse.csr_matrix) -> Popularity:
        return cls(np.asarray(x.sum(axis=0)).ravel())

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.tile(np.log1p(self.counts), (len(users), 1))


@dataclass
class ItemKNN:
    """Item-to-item cosine similarity on co-watches, keeping each item's top neighbours."""

    sim: sparse.csr_matrix
    x: sparse.csr_matrix

    @classmethod
    def fit(cls, x: sparse.csr_matrix, neighbours: int = 100) -> ItemKNN:
        norms = np.sqrt(np.asarray(x.sum(axis=0)).ravel()) + 1e-9
        co = (x.T @ x).toarray().astype(np.float32)
        sim = co / norms[:, None] / norms[None, :]
        np.fill_diagonal(sim, 0)
        keep = np.argpartition(-sim, neighbours, axis=1)[:, :neighbours]
        mask = np.zeros_like(sim, dtype=bool)
        np.put_along_axis(mask, keep, True, axis=1)
        sim[~mask] = 0
        return cls(sparse.csr_matrix(sim), x)

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.asarray((self.x[users] @ self.sim).todense())


@dataclass
class ALS:
    """Implicit-feedback matrix factorisation (Hu, Koren, Volinsky 2008).

    A watch is a confidence of 1 + alpha that the user likes the item; everything unwatched is a weak
    "no". Alternating exact least squares, with the per-user trick Y'CuY = Y'Y + Y'(Cu - I)Y so
    each solve only touches the items that user watched.
    """

    user_f: np.ndarray
    item_f: np.ndarray
    alpha: float
    reg: float

    @classmethod
    def fit(
        cls,
        x: sparse.csr_matrix,
        factors: int = 48,
        alpha: float = 20.0,
        reg: float = 2.0,
        iters: int = 12,
        seed: int = 0,
    ) -> ALS:
        rng = np.random.default_rng(seed)
        n_u, n_i = x.shape
        u = rng.normal(0, 0.01, (n_u, factors))
        v = rng.normal(0, 0.01, (n_i, factors))
        xt = x.T.tocsr()
        for _ in range(iters):
            u = _als_step(x, v, alpha, reg)
            v = _als_step(xt, u, alpha, reg)
        return cls(u.astype(np.float32), v.astype(np.float32), alpha, reg)

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.user_f[users] @ self.item_f.T

    def fold_in(self, items: list[int]) -> np.ndarray:
        """A vector for a user who isn't in the model yet, from the items they just watched."""
        y = self.item_f.astype(np.float64)
        a = y.T @ y + self.reg * np.eye(y.shape[1])
        yi = y[items]
        a += self.alpha * yi.T @ yi
        b = (1 + self.alpha) * yi.sum(axis=0)
        return np.linalg.solve(a, b).astype(np.float32)


def _als_step(x: sparse.csr_matrix, y: np.ndarray, alpha: float, reg: float) -> np.ndarray:
    f = y.shape[1]
    yty = y.T @ y + reg * np.eye(f)
    out = np.zeros((x.shape[0], f))
    for row in range(x.shape[0]):
        idx = x.indices[x.indptr[row] : x.indptr[row + 1]]
        if len(idx) == 0:
            continue
        yi = y[idx]
        a = yty + alpha * yi.T @ yi
        b = (1 + alpha) * yi.sum(axis=0)
        out[row] = np.linalg.solve(a, b)
    return out
