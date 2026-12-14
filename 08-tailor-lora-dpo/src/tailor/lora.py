"""LoRA adapters (Hu et al. 2021) and an int8-frozen base, the idea behind QLoRA (Dettmers et al. 2023).

A frozen weight W (d_in x d_out) gets a trainable low-rank update: W + (alpha / r) * A @ B, with A (d_in x r)
and B (r x d_out). B starts at zero, so a fresh adapter changes nothing. Given the gradient G of the loss
with respect to the effective weight, dA = s * G @ B.T and dB = s * A.T @ G.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

TARGETS = ("wqkv", "wo", "w1", "w2")


@dataclass(frozen=True)
class LoRAConfig:
    rank: int = 8
    alpha: float = 16.0
    targets: tuple[str, ...] = TARGETS
    rslora: bool = False  # scale by alpha / sqrt(rank) (Kalajdzievski 2023), stable at high rank

    @property
    def scale(self) -> float:
        return self.alpha / (self.rank**0.5 if self.rslora else self.rank)


def adapted_keys(base: dict, lc: LoRAConfig) -> list[str]:
    return sorted(k for k in base if k.split(".")[-1] in lc.targets)


def init_adapter(base: dict, lc: LoRAConfig, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    ad = {}
    for k in adapted_keys(base, lc):
        d_in, d_out = base[k].shape
        ad[k + ".A"] = rng.normal(0, 1 / np.sqrt(d_in), (d_in, lc.rank)).astype(np.float32)
        ad[k + ".B"] = np.zeros((lc.rank, d_out), np.float32)
    return ad


def merge(base: dict, adapter: dict, lc: LoRAConfig) -> dict[str, np.ndarray]:
    """Effective weights. Merging once makes inference cost exactly what the base model costs."""
    out = dict(base)
    for k in adapted_keys(base, lc):
        out[k] = base[k] + lc.scale * adapter[k + ".A"] @ adapter[k + ".B"]
    return out


def adapter_grads(full: dict, adapter: dict, lc: LoRAConfig) -> dict[str, np.ndarray]:
    g = {}
    for name in adapter:
        k, part = name.rsplit(".", 1)
        G = full[k]
        if part == "A":
            g[name] = lc.scale * G @ adapter[k + ".B"].T
        else:
            g[name] = lc.scale * adapter[k + ".A"].T @ G
    return g


def n_params(d: dict) -> int:
    return int(sum(v.size for v in d.values()))


def save_adapter(path: Path, adapter: dict, lc: LoRAConfig, meta: dict | None = None) -> None:
    cfg = {**asdict(lc), "targets": list(lc.targets), "meta": meta or {}}
    np.savez_compressed(path, **adapter, lora_config=json.dumps(cfg))


def load_adapter(path: Path) -> tuple[dict, LoRAConfig, dict]:
    d = np.load(path, allow_pickle=False)
    cfg = json.loads(str(d["lora_config"]))
    meta = cfg.pop("meta")
    lc = LoRAConfig(
        rank=cfg["rank"], alpha=cfg["alpha"], targets=tuple(cfg["targets"]), rslora=cfg.get("rslora", False)
    )
    return {k: d[k] for k in d.files if k != "lora_config"}, lc, meta


# ---- int8 base ---------------------------------------------------------------------------------------


def quantize(base: dict) -> dict:
    """Per-output-column symmetric int8 for every matrix; vectors and the embedding table stay float32."""
    q = {}
    for k, w in base.items():
        if w.ndim == 2 and k not in ("wte", "wpe"):
            s = np.maximum(np.abs(w).max(0), 1e-8) / 127
            q[k + ".q"] = np.clip(np.round(w / s), -127, 127).astype(np.int8)
            q[k + ".s"] = s.astype(np.float32)
        else:
            q[k] = w
    return q


def dequantize(q: dict) -> dict:
    out = {}
    for k, v in q.items():
        if k.endswith(".q"):
            out[k[:-2]] = v.astype(np.float32) * q[k[:-2] + ".s"]
        elif not k.endswith(".s"):
            out[k] = v
    return out


def nbytes(d: dict) -> int:
    return int(sum(v.nbytes for v in d.values()))
