"""One frozen base model, many LoRA adapters, one batch (the idea behind S-LoRA and Punica).

Each request names an adapter (or none). Instead of keeping a merged copy of the model per adapter, or
running one batch per adapter, the batch shares the base matmul and adds each row's own low-rank update:

    out[b] = x[b] @ W  +  s * (x[b] @ A[id[b]]) @ B[id[b]]

Adapters with different ranks are zero-padded to the largest rank, which does not change the result.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import lora as L
from .model import Model


@dataclass
class AdapterPool:
    base: dict
    adapters: dict[str, tuple[dict, L.LoRAConfig]] = field(default_factory=dict)

    def add(self, name: str, adapter: dict, lc: L.LoRAConfig) -> None:
        self.adapters[name] = (adapter, lc)
        self._stack = None

    def names(self) -> list[str]:
        return list(self.adapters)

    def _build(self):
        """Stack every adapter into (n+1, d_in, r_max) / (n+1, r_max, d_out); slot 0 is 'no adapter'."""
        names = self.names()
        r = max([lc.rank for _, lc in self.adapters.values()] + [1])
        keys = sorted({k for ad, lc in self.adapters.values() for k in L.adapted_keys(self.base, lc)})
        stack = {}
        for k in keys:
            d_in, d_out = self.base[k].shape
            A = np.zeros((len(names) + 1, d_in, r), np.float32)
            B = np.zeros((len(names) + 1, r, d_out), np.float32)
            for j, n in enumerate(names, 1):
                ad, lc = self.adapters[n]
                if k + ".A" in ad:
                    A[j, :, : lc.rank] = ad[k + ".A"] * lc.scale
                    B[j, : lc.rank] = ad[k + ".B"]
            stack[k] = (A, B)
        self._stack = (names, stack)
        return self._stack

    def slot_ids(self, names: list[str | None]) -> np.ndarray:
        order, _ = self._stack or self._build()
        return np.array([0 if n is None else order.index(n) + 1 for n in names])

    def delta(self, ids: np.ndarray):
        """Segmented low-rank update (like Punica's SGMV): one small matmul pair per adapter in the batch."""
        _, stack = self._stack or self._build()
        groups = [(slot, ids == slot) for slot in np.unique(ids) if slot != 0]

        def fn(key, x):
            if key not in stack or not groups:
                return 0.0
            A, B = stack[key]
            out = np.zeros((*x.shape[:-1], B.shape[-1]), x.dtype)
            for slot, rows in groups:
                out[rows] = (x[rows] @ A[slot]) @ B[slot]
            return out

        return fn

    def merged_bytes(self) -> int:
        """What serving would cost with one merged model copy per adapter."""
        return L.nbytes(self.base) * (1 + len(self.adapters))

    def pooled_bytes(self) -> int:
        return L.nbytes(self.base) + sum(L.nbytes(ad) for ad, _ in self.adapters.values())


def generate(
    pool: AdapterPool, model: Model, requests: list[tuple[str | None, str]], max_new: int = 12, stop: str = "\n"
) -> list[str]:
    """Greedy decode a mixed batch in one pass; every row applies its own adapter on the shared base."""
    from .train import greedy

    ids = pool.slot_ids([a for a, _ in requests])
    return greedy(
        pool.base, model, [p for _, p in requests], max_new, stop, delta_for_rows=lambda rows: pool.delta(ids[rows])
    )


def generate_merged(pool: AdapterPool, model: Model, requests, max_new: int = 12) -> list[str]:
    """Baseline: group requests by adapter and run each group on its own merged weights."""
    from .train import greedy

    outs = [""] * len(requests)
    for name in {a for a, _ in requests}:
        rows = [i for i, (a, _) in enumerate(requests) if a == name]
        if name is None:
            params = pool.base
        else:
            ad, lc = pool.adapters[name]
            params = L.merge(pool.base, ad, lc)
        for i, o in zip(rows, greedy(params, model, [requests[i][1] for i in rows], max_new), strict=False):
            outs[i] = o
    return outs
