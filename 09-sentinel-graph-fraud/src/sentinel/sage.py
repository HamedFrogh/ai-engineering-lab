"""A relational GraphSAGE (Hamilton et al. 2017; one weight per relation as in R-GCN), in NumPy.

Each layer mixes a node's own features with the mean of its neighbours' under each relation:

    H' = relu( H W_self + mean_device(H) W_device + mean_transfer(H) W_transfer + b )

Two layers, then a linear scorer. The model is inductive: it never stores per-node embeddings, so a
brand-new account is scored from its features and its neighbours'. Backward pass written by hand and
checked against finite differences in the tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

RELS = ("device", "transfer")


@dataclass
class SageConfig:
    hidden: int = 32
    layers: int = 2
    lr: float = 1e-2
    weight_decay: float = 1e-4
    epochs: int = 300
    dropout: float = 0.1
    seed: int = 0


def init(d_in: int, cfg: SageConfig) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(cfg.seed)
    p = {}
    dims = [d_in] + [cfg.hidden] * cfg.layers
    for i in range(cfg.layers):
        for r in ("self", *RELS):
            p[f"l{i}.{r}"] = rng.normal(0, np.sqrt(2 / (dims[i] * 3)), (dims[i], dims[i + 1]))
        p[f"l{i}.b"] = np.zeros(dims[i + 1])
    p["out.w"] = rng.normal(0, np.sqrt(1 / cfg.hidden), (cfg.hidden, 1))
    p["out.b"] = np.zeros(1)
    return p


def forward(p: dict, ops: dict[str, sp.csr_matrix], x: np.ndarray, cfg: SageConfig, rng=None):
    h = x
    cache = []
    for i in range(cfg.layers):
        agg = {r: ops[r] @ h for r in RELS}
        z = h @ p[f"l{i}.self"] + sum(agg[r] @ p[f"l{i}.{r}"] for r in RELS) + p[f"l{i}.b"]
        a = np.maximum(z, 0)
        mask = None
        if rng is not None and cfg.dropout > 0:
            mask = (rng.random(a.shape) > cfg.dropout) / (1 - cfg.dropout)
            a = a * mask
        cache.append((h, agg, z, mask))
        h = a
    logit = (h @ p["out.w"] + p["out.b"]).ravel()
    return logit, h, cache


def backward(p, ops, cfg, cache, h_last, dlogit):
    g = {k: np.zeros_like(v) for k, v in p.items()}
    g["out.w"] = h_last.T @ dlogit[:, None]
    g["out.b"] = np.array([dlogit.sum()])
    dh = dlogit[:, None] @ p["out.w"].T
    for i in reversed(range(cfg.layers)):
        h, agg, z, mask = cache[i]
        if mask is not None:
            dh = dh * mask
        dz = dh * (z > 0)
        g[f"l{i}.self"] = h.T @ dz
        g[f"l{i}.b"] = dz.sum(0)
        dh = dz @ p[f"l{i}.self"].T
        for r in RELS:
            g[f"l{i}.{r}"] = agg[r].T @ dz
            dh = dh + ops[r].T @ (dz @ p[f"l{i}.{r}"].T)
    return g


def bce(logit: np.ndarray, y: np.ndarray, w: np.ndarray):
    """Weighted binary cross-entropy (mean over the weights) and its gradient on the logits."""
    pr = 1 / (1 + np.exp(-logit))
    loss = float((w * (np.logaddexp(0, logit) - y * logit)).sum() / w.sum())
    return loss, w * (pr - y) / w.sum()


def train(x, ops, y, train_idx, val_idx, cfg: SageConfig, log=None):
    """Full-batch training with Adam, class-balanced weights, and early stopping on validation PR-AUC."""
    from .metrics import pr_auc

    rng = np.random.default_rng(cfg.seed)
    p = init(x.shape[1], cfg)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v_) for k, v_ in p.items()}
    w = np.zeros(len(y))
    pos = y[train_idx].mean()
    w[train_idx] = np.where(y[train_idx] == 1, 0.5 / pos, 0.5 / (1 - pos))
    best, best_p, hist = -1.0, p, []
    for ep in range(cfg.epochs):
        logit, h, cache = forward(p, ops, x, cfg, rng)
        loss, dlogit = bce(logit, y, w)
        g = backward(p, ops, cfg, cache, h, dlogit)
        for k in p:
            g[k] = g[k] + cfg.weight_decay * p[k]
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
            p[k] = p[k] - cfg.lr * (m[k] / (1 - 0.9 ** (ep + 1))) / (np.sqrt(v[k] / (1 - 0.999 ** (ep + 1))) + 1e-8)
        if ep % 10 == 0 or ep == cfg.epochs - 1:
            score = pr_auc(y[val_idx], predict(p, ops, x, cfg)[val_idx])
            hist.append((ep, loss, score))
            if score > best:
                best, best_p = score, {k: v_.copy() for k, v_ in p.items()}
            if log:
                log(f"epoch {ep:3d}  loss {loss:.4f}  val PR-AUC {score:.3f}")
    return best_p, {"history": hist, "best_val_pr_auc": best}


def train_best(x, ops, y, train_idx, val_idx, cfg: SageConfig, restarts: int = 3, log=None):
    """Train from a few random starts and keep the one with the best validation PR-AUC.

    Full-batch GNN training on a few thousand labels is sensitive to its initialisation; picking the best
    of three starts on validation data (never the test set) removes most of the seed-to-seed swing.
    """
    from dataclasses import replace

    best = None
    for k in range(restarts):
        p, info = train(x, ops, y, train_idx, val_idx, replace(cfg, seed=cfg.seed * 100 + k), log)
        info["restart"] = k
        if best is None or info["best_val_pr_auc"] > best[1]["best_val_pr_auc"]:
            best = (p, info)
    best[1]["restarts"] = restarts
    return best


def predict(p, ops, x, cfg) -> np.ndarray:
    logit, _, _ = forward(p, ops, x, cfg)
    return 1 / (1 + np.exp(-logit))


def embed(p, ops, x, cfg) -> np.ndarray:
    return forward(p, ops, x, cfg)[1]
