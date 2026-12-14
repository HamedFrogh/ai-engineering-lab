"""Train the target model and the small draft model on Tiny Shakespeare, in NumPy, on a CPU."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .model import CharTokenizer, Config, Model, backward, forward, init_params

DATA = Path(__file__).resolve().parents[2] / "data" / "tinyshakespeare.txt"


def load_text() -> tuple[CharTokenizer, np.ndarray, np.ndarray]:
    text = DATA.read_text()
    tok = CharTokenizer("".join(sorted(set(text))))
    ids = np.array(tok.encode(text), dtype=np.int64)
    cut = int(0.9 * len(ids))
    return tok, ids[:cut], ids[cut:]


def batch(ids: np.ndarray, b: int, t: int, rng) -> tuple[np.ndarray, np.ndarray]:
    starts = rng.integers(0, len(ids) - t - 1, b)
    x = np.stack([ids[s : s + t] for s in starts])
    y = np.stack([ids[s + 1 : s + t + 1] for s in starts])
    return x, y


def evaluate(p: dict, cfg: Config, ids: np.ndarray, batches: int = 8, seed: int = 123) -> float:
    rng = np.random.default_rng(seed)
    return float(np.mean([forward(p, cfg, *batch(ids, 16, cfg.ctx, rng))[1] for _ in range(batches)]))


def train(
    cfg: Config, steps: int, batch_size: int = 32, lr: float = 3e-3, seed: int = 0, log=print, every: int = 100
) -> tuple[Model, list[dict]]:
    tok, tr, va = load_text()
    assert cfg.vocab == len(tok.chars)
    p = init_params(cfg, seed)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    rng = np.random.default_rng(seed)
    b1, b2, wd = 0.9, 0.95, 0.01
    history = []
    start = time.time()
    for step in range(1, steps + 1):
        warm = min(1.0, step / 100)
        cur = lr * warm * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        xb, yb = batch(tr, batch_size, cfg.ctx, rng)
        _, loss, cache = forward(p, cfg, xb, yb)
        g = backward(p, cfg, cache)
        norm = np.sqrt(sum(float((x * x).sum()) for x in g.values()))
        scale = min(1.0, 1.0 / (norm + 1e-6))
        for k in p:
            gk = g[k] * scale
            m[k] = b1 * m[k] + (1 - b1) * gk
            v[k] = b2 * v[k] + (1 - b2) * gk * gk
            mh = m[k] / (1 - b1**step)
            vh = v[k] / (1 - b2**step)
            decay = wd * p[k] if p[k].ndim == 2 else 0.0
            p[k] -= (cur * (mh / (np.sqrt(vh) + 1e-8) + decay)).astype(np.float32)
        if step % every == 0 or step == steps:
            val = evaluate(p, cfg, va)
            history.append({"step": step, "train_loss": round(loss, 4), "val_loss": round(val, 4)})
            log(f"step {step:5d}  train {loss:.3f}  val {val:.3f}  {time.time() - start:6.0f}s")
    return Model(cfg, p, tok), history
