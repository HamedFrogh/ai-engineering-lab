"""Training loops: LoRA fine-tuning, full fine-tuning, and greedy decoding for evaluation."""

from __future__ import annotations

import time

import numpy as np

from . import decode
from . import lora as L
from .model import Model, forward
from .model import backward as model_backward
from .tasks import batch


class Adam:
    def __init__(self, params: dict, lr: float, wd: float = 0.0, b1: float = 0.9, b2: float = 0.99):
        self.lr, self.wd, self.b1, self.b2 = lr, wd, b1, b2
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def state_bytes(self) -> int:
        return L.nbytes(self.m) + L.nbytes(self.v)

    def step(self, params: dict, grads: dict, lr: float | None = None) -> None:
        self.t += 1
        lr = self.lr if lr is None else lr
        c1, c2 = 1 - self.b1**self.t, 1 - self.b2**self.t
        for k, g in grads.items():
            g = np.clip(g, -1.0, 1.0)
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            params[k] -= lr * ((self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + 1e-8) + self.wd * params[k])


def cosine(step: int, total: int, lr: float, warm: int = 20) -> float:
    if step < warm:
        return lr * (step + 1) / warm
    return lr * 0.5 * (1 + np.cos(np.pi * (step - warm) / max(1, total - warm)))


def sft_lora(
    model: Model,
    base: dict,
    pairs,
    lc: L.LoRAConfig,
    steps: int,
    lr: float = 3e-3,
    batch_size: int = 32,
    seed: int = 0,
    log=None,
):
    """Train only the adapter. ``base`` may be the dequantized int8 weights (QLoRA-style)."""
    rng = np.random.default_rng(seed)
    ad = L.init_adapter(base, lc, seed)
    opt = Adam(ad, lr)
    hist = []
    t0 = time.perf_counter()
    for s in range(steps):
        x, y, w = batch(model.tok, pairs, rng, batch_size)
        eff = L.merge(base, ad, lc)
        _, loss, cache = forward(eff, model.cfg, x, y, w)
        g = L.adapter_grads(model_backward(eff, model.cfg, cache), ad, lc)
        opt.step(ad, g, cosine(s, steps, lr))
        hist.append(float(loss))
        if log and (s % 50 == 0 or s == steps - 1):
            log(f"step {s:4d}  loss {loss:.3f}")
    return ad, {"loss": hist, "seconds": time.perf_counter() - t0, "optimizer_bytes": opt.state_bytes()}


def sft_full(
    model: Model, base: dict, pairs, steps: int, lr: float = 3e-4, batch_size: int = 32, seed: int = 0, log=None
):
    rng = np.random.default_rng(seed)
    p = {k: v.copy() for k, v in base.items()}
    opt = Adam(p, lr)
    hist = []
    t0 = time.perf_counter()
    for s in range(steps):
        x, y, w = batch(model.tok, pairs, rng, batch_size)
        _, loss, cache = forward(p, model.cfg, x, y, w)
        opt.step(p, model_backward(p, model.cfg, cache), cosine(s, steps, lr))
        hist.append(float(loss))
        if log and (s % 50 == 0 or s == steps - 1):
            log(f"step {s:4d}  loss {loss:.3f}")
    return p, {"loss": hist, "seconds": time.perf_counter() - t0, "optimizer_bytes": opt.state_bytes()}


def greedy(
    params: dict, model: Model, prompts: list[str], max_new: int = 12, stop: str = "\n", delta_for_rows=None
) -> list[str]:
    """Batched greedy decoding with a KV cache; stops each row at ``stop``."""
    tok = model.tok
    stop_id = tok.chars.index(stop)
    ids = decode.run(
        params,
        model.cfg,
        [tok.encode(p) for p in prompts],
        max_new,
        lambda lg, rows: lg.argmax(-1),
        delta_for_rows,
        stop_id,
    )
    return ["".join(tok.chars[c] for c in o if c != stop_id) for o in ids]


def exact_match(params: dict, model: Model, pairs) -> float:
    preds = greedy(params, model, [p for p, _ in pairs])
    return float(np.mean([pr == a.strip() for pr, (_, a) in zip(preds, pairs, strict=False)]))


def lm_val_loss(params: dict, model: Model, n: int = 48, seed: int = 0) -> float:
    """Next-character loss on held-out Shakespeare (the last 10% of the corpus): how much general skill is left."""
    from .tasks import DATA

    text = DATA.read_text()
    ids = np.array(model.tok.encode(text[int(len(text) * 0.9) :]))
    rng = np.random.default_rng(seed)
    t = model.cfg.ctx
    starts = rng.integers(0, len(ids) - t - 1, n)
    x = np.stack([ids[s : s + t] for s in starts])
    y = np.stack([ids[s + 1 : s + t + 1] for s in starts])
    return float(forward(params, model.cfg, x, y)[1])
