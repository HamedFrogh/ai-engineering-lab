"""Incremental decoding with a key/value cache, so sampling costs one token of compute per step.

Rows in a call must share a prompt length (callers group them); every row then grows in lockstep.
``delta`` adds per-row LoRA updates, exactly as in ``model.forward``.
"""

from __future__ import annotations

import numpy as np

from .model import EPS, Config, gelu, softmax


def _layer(p: dict, cfg: Config, i: int, x: np.ndarray, kv: list, pos0: int, delta):
    b, t, _ = x.shape
    h, hd = cfg.heads, cfg.head_dim

    def mm(z, key):
        out = z @ p[key]
        return out if delta is None else out + delta(key, z)

    n1 = x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * p[f"l{i}.ln1"]
    q, k, v = np.split(mm(n1, f"l{i}.wqkv"), 3, axis=-1)
    q, k, v = (z.reshape(b, t, h, hd).transpose(0, 2, 1, 3) for z in (q, k, v))
    if kv[i] is None:
        kv[i] = (k, v)
    else:
        kv[i] = (np.concatenate([kv[i][0], k], 2), np.concatenate([kv[i][1], v], 2))
    K, V = kv[i]
    s = q @ K.transpose(0, 1, 3, 2) / np.sqrt(hd)
    total = K.shape[2]
    qpos = pos0 + np.arange(t)[:, None]
    s = np.where(np.arange(total)[None, :] <= qpos, s, -1e9)
    y = (softmax(s) @ V).transpose(0, 2, 1, 3).reshape(b, t, cfg.dim)
    x = x + mm(y, f"l{i}.wo")
    n2 = x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * p[f"l{i}.ln2"]
    return x + mm(gelu(mm(n2, f"l{i}.w1")), f"l{i}.w2")


def step(p: dict, cfg: Config, ids: np.ndarray, kv: list, pos0: int, delta=None) -> np.ndarray:
    """Feed tokens ids (B, t) at positions pos0.. and return the logits of the last one (B, V)."""
    x = p["wte"][ids] + p["wpe"][pos0 : pos0 + ids.shape[1]]
    for i in range(cfg.layers):
        x = _layer(p, cfg, i, x, kv, pos0, delta)
    x = x[:, -1]
    x = x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * p["lnf"]
    return x @ p["wte"].T


def run(p: dict, cfg: Config, prompts: list[list[int]], new: int, pick, delta_for_rows=None, stop: int | None = None):
    """Generate ``new`` tokens for each prompt. ``pick(logits, rows) -> next ids`` chooses (greedy or sampled).

    Returns lists of generated ids (generation stops early for a row once it emits ``stop``).
    """
    out: list[list[int]] = [[] for _ in prompts]
    lens = np.array([len(s) for s in prompts])
    for ln in np.unique(lens):
        rows = np.where(lens == ln)[0]
        delta = delta_for_rows(rows) if delta_for_rows else None
        kv: list = [None] * cfg.layers
        logits = step(p, cfg, np.array([prompts[r] for r in rows]), kv, 0, delta)
        alive = np.ones(len(rows), bool)
        for j in range(new):
            nxt = pick(logits, rows)
            for a, r in enumerate(rows):
                if alive[a]:
                    out[r].append(int(nxt[a]))
                    if stop is not None and nxt[a] == stop:
                        alive[a] = False
            if not alive.any() or j == new - 1 or ln + j + 1 >= cfg.ctx:
                break
            logits = step(p, cfg, nxt[:, None], kv, ln + j, delta)
    return out
