"""A small GPT (pre-norm, RMSNorm, causal multi-head attention, GELU MLP, tied embeddings) in NumPy.

Two code paths share the same weights:

- ``forward`` / ``backward``: whole sequences at once, for training (hand-written backprop, checked
  against finite differences in the tests).
- ``Model.layer_qkv`` / ``attend`` / ``layer_out``: the pieces the inference engine calls token by
  token, reading keys and values from its cache instead of recomputing them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

EPS = 1e-5


@dataclass(frozen=True)
class Config:
    vocab: int
    ctx: int = 128
    dim: int = 128
    heads: int = 4
    layers: int = 4

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads


def init_params(cfg: Config, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    d = cfg.dim
    p = {
        "wte": rng.normal(0, 0.02, (cfg.vocab, d)),
        "wpe": rng.normal(0, 0.01, (cfg.ctx, d)),
        "lnf": np.ones(d),
    }
    proj_std = 0.02 / np.sqrt(2 * cfg.layers)
    for i in range(cfg.layers):
        p[f"l{i}.ln1"] = np.ones(d)
        p[f"l{i}.wqkv"] = rng.normal(0, 0.02, (d, 3 * d))
        p[f"l{i}.wo"] = rng.normal(0, proj_std, (d, d))
        p[f"l{i}.ln2"] = np.ones(d)
        p[f"l{i}.w1"] = rng.normal(0, 0.02, (d, 4 * d))
        p[f"l{i}.w2"] = rng.normal(0, proj_std, (4 * d, d))
    return {k: v.astype(np.float32) for k, v in p.items()}


# ---- building blocks -------------------------------------------------------------------------------


def rmsnorm(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * g


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


# ---- training path ---------------------------------------------------------------------------------


def forward(p: dict, cfg: Config, idx: np.ndarray, targets: np.ndarray | None = None):
    """idx (B, T) -> logits (B, T, V), loss, cache for backward."""
    b, t = idx.shape
    h, hd = cfg.heads, cfg.head_dim
    x = p["wte"][idx] + p["wpe"][:t]
    cache = {"idx": idx, "layers": []}
    mask = np.triu(np.full((t, t), -1e9, dtype=np.float32), 1)
    for i in range(cfg.layers):
        lc = {"x_in": x}
        r1 = np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
        n1 = x / r1 * p[f"l{i}.ln1"]
        qkv = n1 @ p[f"l{i}.wqkv"]
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(b, t, h, hd).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, h, hd).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, h, hd).transpose(0, 2, 1, 3)
        att = softmax(q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd) + mask)
        y = (att @ v).transpose(0, 2, 1, 3).reshape(b, t, cfg.dim)
        x = x + y @ p[f"l{i}.wo"]
        lc.update(r1=r1, n1=n1, q=q, k=k, v=v, att=att, y=y, x_mid=x)
        r2 = np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
        n2 = x / r2 * p[f"l{i}.ln2"]
        a = n2 @ p[f"l{i}.w1"]
        g = gelu(a)
        x = x + g @ p[f"l{i}.w2"]
        lc.update(r2=r2, n2=n2, a=a, g=g)
        cache["layers"].append(lc)
    rf = np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
    nf = x / rf * p["lnf"]
    logits = nf @ p["wte"].T
    cache.update(x_final=x, rf=rf, nf=nf)
    loss = None
    if targets is not None:
        probs = softmax(logits)
        loss = float(-np.log(probs.reshape(-1, cfg.vocab)[np.arange(b * t), targets.ravel()] + 1e-12).mean())
        cache.update(probs=probs, targets=targets)
    return logits, loss, cache


def _rmsnorm_back(dn: np.ndarray, x: np.ndarray, r: np.ndarray, g: np.ndarray):
    dg = (dn * x / r).reshape(-1, x.shape[-1]).sum(0)
    dxh = dn * g
    xh = x / r
    dx = (dxh - xh * (dxh * xh).mean(-1, keepdims=True)) / r
    return dx, dg


def _gelu_back(a: np.ndarray) -> np.ndarray:
    c = 0.7978845608
    u = c * (a + 0.044715 * a**3)
    th = np.tanh(u)
    return 0.5 * (1 + th) + 0.5 * a * (1 - th**2) * c * (1 + 3 * 0.044715 * a**2)


def backward(p: dict, cfg: Config, cache: dict) -> dict[str, np.ndarray]:
    b, t = cache["idx"].shape
    h, hd = cfg.heads, cfg.head_dim
    grads = {k: np.zeros_like(v) for k, v in p.items()}
    dlogits = cache["probs"].copy()
    dlogits.reshape(-1, cfg.vocab)[np.arange(b * t), cache["targets"].ravel()] -= 1
    dlogits /= b * t
    grads["wte"] += dlogits.reshape(-1, cfg.vocab).T @ cache["nf"].reshape(-1, cfg.dim)
    dnf = dlogits @ p["wte"]
    dx, grads["lnf"] = _rmsnorm_back(dnf, cache["x_final"], cache["rf"], p["lnf"])
    for i in reversed(range(cfg.layers)):
        lc = cache["layers"][i]
        # MLP
        grads[f"l{i}.w2"] += lc["g"].reshape(-1, 4 * cfg.dim).T @ dx.reshape(-1, cfg.dim)
        dg = dx @ p[f"l{i}.w2"].T
        da = dg * _gelu_back(lc["a"])
        grads[f"l{i}.w1"] += lc["n2"].reshape(-1, cfg.dim).T @ da.reshape(-1, 4 * cfg.dim)
        dn2 = da @ p[f"l{i}.w1"].T
        dxm, grads[f"l{i}.ln2"] = _rmsnorm_back(dn2, lc["x_mid"], lc["r2"], p[f"l{i}.ln2"])
        dx = dx + dxm
        # attention
        grads[f"l{i}.wo"] += lc["y"].reshape(-1, cfg.dim).T @ dx.reshape(-1, cfg.dim)
        dy = (dx @ p[f"l{i}.wo"].T).reshape(b, t, h, hd).transpose(0, 2, 1, 3)
        att, q, k, v = lc["att"], lc["q"], lc["k"], lc["v"]
        dv = att.transpose(0, 1, 3, 2) @ dy
        datt = dy @ v.transpose(0, 1, 3, 2)
        ds = att * (datt - (datt * att).sum(-1, keepdims=True)) / np.sqrt(hd)
        dq = ds @ k
        dk = ds.transpose(0, 1, 3, 2) @ q
        dqkv = np.concatenate([z.transpose(0, 2, 1, 3).reshape(b, t, cfg.dim) for z in (dq, dk, dv)], axis=-1)
        grads[f"l{i}.wqkv"] += lc["n1"].reshape(-1, cfg.dim).T @ dqkv.reshape(-1, 3 * cfg.dim)
        dn1 = dqkv @ p[f"l{i}.wqkv"].T
        dxi, grads[f"l{i}.ln1"] = _rmsnorm_back(dn1, lc["x_in"], lc["r1"], p[f"l{i}.ln1"])
        dx = dx + dxi
    np.add.at(grads["wte"], cache["idx"], dx)
    grads["wpe"][:t] += dx.sum(0)
    return grads


# ---- tokenizer and saved model ---------------------------------------------------------------------


@dataclass
class CharTokenizer:
    chars: str

    def encode(self, s: str) -> list[int]:
        lookup = {c: i for i, c in enumerate(self.chars)}
        return [lookup[c] for c in s if c in lookup]

    def decode(self, ids) -> str:
        return "".join(self.chars[i] for i in ids)


@dataclass
class Model:
    cfg: Config
    params: dict[str, np.ndarray]
    tok: CharTokenizer

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **self.params, config=json.dumps(asdict(self.cfg)), chars=self.tok.chars)

    @classmethod
    def load(cls, path: Path) -> Model:
        d = np.load(path, allow_pickle=False)
        cfg = Config(**json.loads(str(d["config"])))
        params = {k: d[k] for k in d.files if k not in ("config", "chars")}
        return cls(cfg, params, CharTokenizer(str(d["chars"])))

    # Pieces for the inference engine. x is (n_tokens, dim) for any mix of sequences.
    def embed(self, tokens: np.ndarray, positions: np.ndarray) -> np.ndarray:
        return self.params["wte"][tokens] + self.params["wpe"][positions]

    def layer_qkv(self, i: int, x: np.ndarray):
        n1 = rmsnorm(x, self.params[f"l{i}.ln1"])
        q, k, v = np.split(n1 @ self.params[f"l{i}.wqkv"], 3, axis=-1)
        h, hd = self.cfg.heads, self.cfg.head_dim
        return q.reshape(-1, h, hd), k.reshape(-1, h, hd), v.reshape(-1, h, hd)

    def layer_out(self, i: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x = x + y.reshape(len(x), -1) @ self.params[f"l{i}.wo"]
        n2 = rmsnorm(x, self.params[f"l{i}.ln2"])
        return x + gelu(n2 @ self.params[f"l{i}.w1"]) @ self.params[f"l{i}.w2"]

    def head(self, x: np.ndarray) -> np.ndarray:
        return rmsnorm(x, self.params["lnf"]) @ self.params["wte"].T


def attend(q: np.ndarray, k: np.ndarray, v: np.ndarray, q_pos: np.ndarray, k_pos: np.ndarray) -> np.ndarray:
    """q (n, h, hd) against k, v (m, h, hd); a query sees keys at positions <= its own."""
    s = np.einsum("nhd,mhd->hnm", q, k) / np.sqrt(q.shape[-1])
    s = np.where(k_pos[None, None, :] <= q_pos[None, :, None], s, -1e9)
    return np.einsum("hnm,mhd->nhd", softmax(s), v)
