"""A tiny 1-D CNN, trained in plain NumPy.

Architecture (channels-last, "valid" padding, input is one second of 3-axis data):

    input   128 x 3
    conv1   k=5, stride 2, 8 filters, ReLU   -> 62 x 8
    conv2   k=5, stride 2, 16 filters, ReLU  -> 29 x 16
    global average pool                       -> 16
    dense   4 logits

852 parameters and about 26k multiply-accumulates per inference. Small enough for a Cortex-M0+ with a
few kilobytes of RAM. Training uses hand-written forward and backward passes (im2col + matmul) and Adam,
so the project has no deep-learning framework dependency and every number is inspectable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fixedpoint import rounded_div
from .signals import AXES, CLASSES, COUNTS_PER_G, WINDOW

KERNEL = 5
STRIDE = 2
C1 = 8
C2 = 16


def out_len(n: int) -> int:
    return (n - KERNEL) // STRIDE + 1


L1 = out_len(WINDOW)
L2 = out_len(L1)


def center_counts(x: np.ndarray) -> np.ndarray:
    """Remove each window's per-axis mean (gravity, bias) in integer arithmetic. (N, T, A) -> int64."""
    x = np.asarray(x, dtype=np.int64)
    mean = rounded_div(x.sum(axis=1, keepdims=True), x.shape[1])
    return x - mean


def to_float_input(x_counts: np.ndarray) -> np.ndarray:
    return center_counts(x_counts).astype(np.float64) / COUNTS_PER_G


def _windows(length: int) -> np.ndarray:
    return np.arange(out_len(length))[:, None] * STRIDE + np.arange(KERNEL)[None, :]


@dataclass
class Params:
    w1: np.ndarray  # (C1, K, AXES)
    b1: np.ndarray
    w2: np.ndarray  # (C2, K, C1)
    b2: np.ndarray
    w3: np.ndarray  # (n_classes, C2)
    b3: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return {k: getattr(self, k) for k in ("w1", "b1", "w2", "b2", "w3", "b3")}

    @classmethod
    def from_dict(cls, d) -> Params:
        return cls(**{k: np.asarray(d[k], dtype=np.float64) for k in ("w1", "b1", "w2", "b2", "w3", "b3")})

    def count(self) -> int:
        return int(sum(v.size for v in self.as_dict().values()))


def init_params(seed: int) -> Params:
    rng = np.random.default_rng(seed)

    def he(shape: tuple[int, ...], fan_in: int) -> np.ndarray:
        return rng.normal(scale=np.sqrt(2.0 / fan_in), size=shape)

    n = len(CLASSES)
    return Params(
        w1=he((C1, KERNEL, AXES), KERNEL * AXES),
        b1=np.zeros(C1),
        w2=he((C2, KERNEL, C1), KERNEL * C1),
        b2=np.zeros(C2),
        w3=he((n, C2), C2) * 0.5,
        b3=np.zeros(n),
    )


def _conv_forward(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = _windows(x.shape[1])
    cols = x[:, idx, :].reshape(x.shape[0], idx.shape[0], -1)  # (B, Lout, K*Cin)
    return cols @ w.reshape(w.shape[0], -1).T + b, cols


def _conv_backward(dy: np.ndarray, cols: np.ndarray, w: np.ndarray, in_shape: tuple[int, ...]):
    cout = w.shape[0]
    dw = (cols.reshape(-1, cols.shape[-1]).T @ dy.reshape(-1, cout)).T.reshape(w.shape)
    db = dy.sum(axis=(0, 1))
    dcols = (dy @ w.reshape(cout, -1)).reshape(dy.shape[0], dy.shape[1], KERNEL, -1)
    dx = np.zeros(in_shape)
    positions = np.arange(dy.shape[1]) * STRIDE
    for j in range(KERNEL):
        dx[:, positions + j, :] += dcols[:, :, j, :]
    return dx, dw, db


def forward(p: Params, x: np.ndarray, keep: bool = False):
    """x: (B, WINDOW, AXES) float. Returns logits, and the intermediate tensors when keep=True."""
    z1, cols1 = _conv_forward(x, p.w1, p.b1)
    a1 = np.maximum(z1, 0.0)
    z2, cols2 = _conv_forward(a1, p.w2, p.b2)
    a2 = np.maximum(z2, 0.0)
    pooled = a2.mean(axis=1)
    logits = pooled @ p.w3.T + p.b3
    if keep:
        return logits, {
            "x": x,
            "cols1": cols1,
            "z1": z1,
            "a1": a1,
            "cols2": cols2,
            "z2": z2,
            "a2": a2,
            "pooled": pooled,
        }
    return logits


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def loss_and_grads(p: Params, x: np.ndarray, y: np.ndarray, weight_decay: float) -> tuple[float, dict]:
    logits, c = forward(p, x, keep=True)
    probs = _softmax(logits)
    n = x.shape[0]
    loss = float(-np.log(probs[np.arange(n), y] + 1e-12).mean())
    d = probs
    d[np.arange(n), y] -= 1.0
    d /= n
    g = {"w3": d.T @ c["pooled"], "b3": d.sum(axis=0)}
    da2 = np.repeat((d @ p.w3)[:, None, :], c["a2"].shape[1], axis=1) / c["a2"].shape[1]
    dz2 = da2 * (c["z2"] > 0)
    da1, g["w2"], g["b2"] = _conv_backward(dz2, c["cols2"], p.w2, c["a1"].shape)
    dz1 = da1 * (c["z1"] > 0)
    _, g["w1"], g["b1"] = _conv_backward(dz1, c["cols1"], p.w1, c["x"].shape)
    for k in ("w1", "w2", "w3"):
        g[k] = g[k] + weight_decay * getattr(p, k)
    return loss, g


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 1e-4
    seed: int = 7


@dataclass
class TrainHistory:
    loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)


def predict(p: Params, x: np.ndarray, batch: int = 512) -> np.ndarray:
    return np.concatenate([forward(p, x[i : i + batch]).argmax(axis=1) for i in range(0, len(x), batch)])


def train(
    x: np.ndarray, y: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, cfg: TrainConfig, log=None
) -> tuple[Params, TrainHistory]:
    """Adam with a cosine learning-rate schedule; keeps the weights with the best validation accuracy."""
    rng = np.random.default_rng(cfg.seed)
    p = init_params(cfg.seed)
    m = {k: np.zeros_like(v) for k, v in p.as_dict().items()}
    v = {k: np.zeros_like(val) for k, val in p.as_dict().items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    step = 0
    steps_total = cfg.epochs * int(np.ceil(len(x) / cfg.batch_size))
    hist = TrainHistory()
    best = (-1.0, p)
    for epoch in range(cfg.epochs):
        order = rng.permutation(len(x))
        losses = []
        for i in range(0, len(x), cfg.batch_size):
            batch = order[i : i + cfg.batch_size]
            loss, grads = loss_and_grads(p, x[batch], y[batch], cfg.weight_decay)
            losses.append(loss)
            step += 1
            lr = cfg.lr * 0.5 * (1 + np.cos(np.pi * step / steps_total))
            for k, gk in grads.items():
                m[k] = b1 * m[k] + (1 - b1) * gk
                v[k] = b2 * v[k] + (1 - b2) * gk * gk
                mh = m[k] / (1 - b1**step)
                vh = v[k] / (1 - b2**step)
                setattr(p, k, getattr(p, k) - lr * mh / (np.sqrt(vh) + eps))
        acc = float((predict(p, x_val) == y_val).mean())
        hist.loss.append(float(np.mean(losses)))
        hist.val_acc.append(acc)
        if acc > best[0]:
            best = (acc, Params.from_dict({k: val.copy() for k, val in p.as_dict().items()}))
        if log:
            log(f"epoch {epoch + 1:2d}/{cfg.epochs}  loss {hist.loss[-1]:.4f}  val acc {acc:.4f}")
    return best[1], hist
