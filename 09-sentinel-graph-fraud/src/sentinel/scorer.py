"""Online scoring: add a brand-new account to the graph and score it with the trained GraphSAGE.

GraphSAGE keeps no per-account embedding, so a new account needs no retraining: it is scored from its own
features and the accounts it touches. The answer comes with the evidence an analyst needs: which linked
accounts look bad, and the suspected ring they form together.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import graph as G
from . import pipeline as P
from . import sage as S
from .simulate import FEATURES

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"


def train_and_save(seed: int = 0, path: Path | None = None, epochs: int | None = None) -> dict:
    s = P.make_split(seed)
    cfg = S.SageConfig(seed=seed, **({"epochs": epochs} if epochs else {}))
    x = G.node_features(s.world, s.train)
    p, info = S.train_best(x, s.ops, s.y_train, s.train, s.val, cfg)
    score = S.predict(p, s.ops, x, cfg)
    neg = np.sort(score[s.val][s.y_train[s.val] == 0])
    threshold = float(neg[int(0.99 * (len(neg) - 1))])  # 1% of ordinary validation accounts above it
    path = path or ARTIFACTS / "sage.npz"
    meta = {
        "seed": seed,
        "cfg": asdict(cfg),
        "threshold": threshold,
        "val_pr_auc": info["best_val_pr_auc"],
        "test_pr_auc": P.evaluate(s, score)["pr_auc"],
    }
    np.savez_compressed(path, **p, meta=json.dumps(meta))
    return meta


class Scorer:
    def __init__(self, path: Path | None = None):
        d = np.load(path or ARTIFACTS / "sage.npz", allow_pickle=False)
        self.meta = json.loads(str(d["meta"]))
        self.p = {k: d[k] for k in d.files if k != "meta"}
        self.cfg = S.SageConfig(**self.meta["cfg"])
        self.split = P.make_split(self.meta["seed"])
        # freeze the feature scaling the model was trained with, so new accounts are scaled the same way
        self._fit_scaler(self.split.train)
        self.threshold = self.meta["threshold"]
        self.added = 0
        self._refresh()

    def _fit_scaler(self, rows):
        x = self._log(self.split.world.X)
        self.mu, self.sd = x[rows].mean(0), x[rows].std(0) + 1e-6

    @staticmethod
    def _log(x):
        x = x.copy()
        for c in G.LOG_COLS:
            j = FEATURES.index(c)
            x[:, j] = np.log1p(x[:, j])
        return x

    def _scale(self, X):
        return (self._log(X) - self.mu) / self.sd

    def _refresh(self):
        s = self.split
        s.rel = G.relations(s.world)
        s.ops = {k: G.mean_operator(v) for k, v in s.rel.items()}
        self.scores = S.predict(self.p, s.ops, self._scale(s.world.X), self.cfg)

    def explain(self, a: int, depth: int = 2) -> dict:
        s = self.split
        links = {r: s.rel[r][a].indices.tolist() for r in ("device", "transfer")}
        # suspected ring: accounts within `depth` links whose own score is above the threshold
        seen, frontier, ring = {a}, {a}, []
        both = s.rel["device"] + s.rel["transfer"]
        for _ in range(depth):
            nxt = set()
            for u in frontier:
                for v in both[u].indices:
                    if v not in seen and self.scores[v] >= self.threshold:
                        seen.add(int(v))
                        nxt.add(int(v))
                        ring.append(int(v))
            frontier = nxt
        return {
            "account": int(a),
            "score": round(float(self.scores[a]), 4),
            "flagged": bool(self.scores[a] >= self.threshold),
            "shared_device_with": [{"account": v, "score": round(float(self.scores[v]), 3)} for v in links["device"]][
                :20
            ],
            "sent_or_received_from": [
                {"account": v, "score": round(float(self.scores[v]), 3)} for v in links["transfer"]
            ][:20],
            "suspected_ring": sorted(ring)[:50],
        }

    def _brief(self, v: int) -> dict:
        return {"account": int(v), "score": round(float(self.scores[v]), 3)}

    def add_account(self, features: dict, devices: list[int], new_devices: int, transfers: list[dict]) -> dict:
        """Insert an account with its device links and transfers, rescore the graph, explain the result."""
        w = self.split.world
        a = w.n
        row = np.array([[float(features.get(f, 0.0)) for f in FEATURES]])
        top_dev = int(w.device_edges[:, 1].max()) + 1
        devs = list(devices) + list(range(top_dev, top_dev + new_devices))
        w.X = np.vstack([w.X, row])
        w.created = np.append(w.created, 120.0 - float(features.get("account_age_days", 0.0)))
        w.is_fraud = np.append(w.is_fraud, 0)
        w.camouflaged = np.append(w.camouflaged, 0)
        w.ring = np.append(w.ring, -1)
        if devs:
            w.device_edges = np.vstack([w.device_edges, [[a, d] for d in devs]])
        if transfers:
            w.transfers = np.vstack([w.transfers, [[t["from"], t["to"], 120.0, t["amount"]] for t in transfers]])
        self.added += 1
        self._refresh()
        return self.explain(a)

    def queue(self, limit: int = 20) -> list[dict]:
        idx = self.split.test[np.argsort(-self.scores[self.split.test], kind="stable")[:limit]]
        return [{"account": int(i), "score": round(float(self.scores[i]), 4)} for i in idx]
