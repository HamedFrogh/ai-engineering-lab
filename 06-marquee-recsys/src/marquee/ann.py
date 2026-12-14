"""IVF-PQ: an approximate nearest-neighbour index for maximum inner product search, from scratch.

The same design as FAISS's IndexIVFPQ, in about 150 lines of NumPy:

- **MIPS to L2.** Recommenders want the items with the largest dot product, not the closest. Adding
  one coordinate, sqrt(M^2 - |x|^2) to items and 0 to queries, turns one into the other exactly.
- **IVF.** k-means splits the catalogue into ``nlist`` cells; a query only scans the ``nprobe``
  cells nearest to it.
- **PQ.** Each item's residual from its cell centre is cut into ``m`` pieces, and each piece stored
  as the index (one byte) of the nearest of 256 learned centroids. A 64-d float32 vector (260 bytes
  once augmented) becomes 8 bytes. Distances are computed from lookup tables without decoding.
- **Refine.** Optionally re-score the best PQ candidates with the exact vectors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def kmeans(x: np.ndarray, k: int, iters: int = 15, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        assign = assign_nearest(x, c)
        for j in range(k):
            members = x[assign == j]
            c[j] = members.mean(axis=0) if len(members) else x[rng.integers(len(x))]
    return c


def assign_nearest(x: np.ndarray, c: np.ndarray, chunk: int = 8192) -> np.ndarray:
    out = np.empty(len(x), dtype=np.int64)
    cn = (c**2).sum(axis=1)
    for s in range(0, len(x), chunk):
        out[s : s + chunk] = (cn[None, :] - 2 * x[s : s + chunk] @ c.T).argmin(axis=1)
    return out


@dataclass
class IVFPQ:
    coarse: np.ndarray  # (nlist, D) cell centres in augmented space
    codebooks: np.ndarray  # (m, 256, D/m)
    lists: list[np.ndarray]  # item ids per cell
    codes: list[np.ndarray]  # (n_in_cell, m) uint8 per cell
    max_norm: float
    dim: int  # original dimension
    vectors: np.ndarray | None  # exact vectors, kept only if refining

    @classmethod
    def build(cls, x: np.ndarray, nlist: int = 256, m: int = 8, keep_vectors: bool = True, seed: int = 0) -> IVFPQ:
        x = np.asarray(x, dtype=np.float32)
        n, d = x.shape
        nlist = max(1, min(nlist, n // 100))  # at least ~100 items per cell
        max_norm = float(np.linalg.norm(x, axis=1).max())
        xa = _augment_items(x, max_norm, m)
        coarse = kmeans(xa[np.random.default_rng(seed).permutation(n)[: max(nlist * 40, 1)]], nlist, seed=seed)
        assign = assign_nearest(xa, coarse)
        resid = xa - coarse[assign]
        sub = xa.shape[1] // m
        rng = np.random.default_rng(seed + 1)
        sample = resid[rng.permutation(n)[: min(n, 256 * 60)]]
        codebooks = np.stack(
            [kmeans(sample[:, j * sub : (j + 1) * sub], 256, iters=10, seed=seed + j) for j in range(m)]
        )
        allcodes = np.stack(
            [assign_nearest(resid[:, j * sub : (j + 1) * sub], codebooks[j]) for j in range(m)], axis=1
        ).astype(np.uint8)
        order = np.argsort(assign, kind="stable")
        bounds = np.searchsorted(assign[order], np.arange(nlist + 1))
        lists = [order[bounds[c] : bounds[c + 1]] for c in range(nlist)]
        codes = [allcodes[ids] for ids in lists]
        return cls(coarse, codebooks, lists, codes, max_norm, d, x if keep_vectors else None)

    @property
    def m(self) -> int:
        return self.codebooks.shape[0]

    def code_bytes(self) -> int:
        return sum(c.nbytes for c in self.codes)

    def search(self, queries: np.ndarray, k: int = 10, nprobe: int = 16, refine: int = 100) -> tuple[np.ndarray, float]:
        """Top-k item ids by inner product for each query; also the mean share of the catalogue scanned."""
        q = np.asarray(queries, dtype=np.float32)
        qa = np.zeros((len(q), self.coarse.shape[1]), dtype=np.float32)
        qa[:, : self.dim] = q
        n_total = sum(len(ids) for ids in self.lists)
        sub = self.coarse.shape[1] // self.m
        out = np.full((len(q), k), -1, dtype=np.int64)  # -1 where fewer than k items were scanned
        scanned = 0
        cell_d = (self.coarse**2).sum(1)[None, :] - 2 * qa @ self.coarse.T
        probes = np.argsort(cell_d, axis=1)[:, :nprobe]
        for qi in range(len(q)):
            ids_all, dist_all = [np.zeros(0, np.int64)], [np.zeros(0)]
            for c in probes[qi]:
                ids = self.lists[c]
                if len(ids) == 0:
                    continue
                r = (qa[qi] - self.coarse[c]).reshape(self.m, sub)
                table = ((self.codebooks - r[:, None, :]) ** 2).sum(-1)  # (m, 256)
                dist = table[np.arange(self.m)[None, :], self.codes[c]].sum(axis=1)
                ids_all.append(ids)
                dist_all.append(dist)
                scanned += len(ids)
            ids_c = np.concatenate(ids_all)
            dist_c = np.concatenate(dist_all)
            take = min(len(ids_c), max(k, refine if self.vectors is not None else k))
            if take == 0:
                continue
            best = np.argpartition(dist_c, take - 1)[:take]
            cand = ids_c[best]
            if self.vectors is not None and refine:
                score = self.vectors[cand] @ q[qi]
                top = cand[np.argsort(-score)[:k]]
            else:
                top = cand[np.argsort(dist_c[best])[:k]]
            out[qi, : len(top)] = top
        return out, scanned / (len(q) * n_total)


def _augment_items(x: np.ndarray, max_norm: float, m: int) -> np.ndarray:
    extra = np.sqrt(np.maximum(max_norm**2 - (x**2).sum(axis=1), 0))[:, None]
    xa = np.hstack([x, extra])
    pad = (-xa.shape[1]) % m
    return np.hstack([xa, np.zeros((len(x), pad), dtype=np.float32)]).astype(np.float32)


def exact_top_k(items: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    s = queries @ items.T
    idx = np.argpartition(-s, k - 1, axis=1)[:, :k]
    return np.take_along_axis(idx, np.take_along_axis(s, idx, 1).argsort(axis=1)[:, ::-1], 1)


def recall(approx: np.ndarray, exact: np.ndarray) -> float:
    return float(np.mean([len(set(a) & set(e)) / len(e) for a, e in zip(approx, exact, strict=True)]))


def synthetic_catalogue(n: int = 100_000, dim: int = 64, clusters: int = 200, n_queries: int = 500, seed: int = 3):
    """Clustered embeddings with a spread of norms (popular items have larger norms), like real item factors."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 1, (clusters, dim))
    which = rng.integers(0, clusters, n)
    items = centres[which] + rng.normal(0, 0.6, (n, dim))
    items *= rng.lognormal(0, 0.25, n)[:, None]
    queries = centres[rng.integers(0, clusters, n_queries)] + rng.normal(0, 0.8, (n_queries, dim))
    return items.astype(np.float32), queries.astype(np.float32)
