"""The leakage benchmark.

Train the same model on training sets built three ways, then score the test period two ways:
offline (with features built the same way as training) and in production (with the values the
online store would really have served at each prediction time, replayed event by event). The gap
between the two is what a team would discover only after launch.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

from .offline import MODES, OfflineStore
from .online import OnlineStore, event_stream
from .registry import DAY, FEATURES
from .simulate import World, simulate

TRAIN_END_DAY = 119  # every training label window ends before the test period starts
TEST_START_DAY = 120


def split(world: World) -> tuple[np.ndarray, np.ndarray]:
    t = world.labels["t"]
    train = t + 7 * DAY <= TRAIN_END_DAY * DAY
    test = t >= TEST_START_DAY * DAY
    return np.flatnonzero(train), np.flatnonzero(test)


def replay_online(world: World, rows: np.ndarray) -> tuple[np.ndarray, list[float], OnlineStore]:
    """Serve every row from the online store at its own time, ingesting events as they become visible."""
    store = OnlineStore(world.signup_ts, world.plan_plus)
    events = event_stream(world)
    c, t = world.labels["customer"][rows], world.labels["t"][rows]
    order = np.argsort(t, kind="stable")
    out = np.zeros((len(rows), len(FEATURES)))
    lat = []
    i = 0
    for j in order:
        tj = int(t[j])
        while i < len(events) and events[i][0] <= tj:
            avail, ts, cust, source, fields = events[i]
            store.ingest(source, cust, ts, avail, fields)
            i += 1
        t0 = time.perf_counter()
        out[j] = store.vector(int(c[j]), tj)
        lat.append(time.perf_counter() - t0)
    return out, lat, store


def model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=31, random_state=0)


def run(n_customers: int = 4_000, seed: int = 12) -> dict:
    world = simulate(n_customers, seed)
    off = OfflineStore(world)
    tr, te = split(world)
    lab = world.labels
    y_tr, y_te = lab["y"][tr], lab["y"][te]

    t0 = time.perf_counter()
    off.features(lab["customer"], lab["t"], "pit")
    join_s = time.perf_counter() - t0

    served, lat, store = replay_online(world, te)
    methods = {}
    for mode in MODES:
        x_tr = off.features(lab["customer"][tr], lab["t"][tr], mode)
        x_te = off.features(lab["customer"][te], lab["t"][te], mode)
        m = model().fit(x_tr, y_tr)
        p_off, p_prod = m.predict_proba(x_te)[:, 1], m.predict_proba(served)[:, 1]
        differs = ~np.isclose(x_te, served, rtol=0, atol=1e-9)
        methods[mode] = {
            "offline_auc": round(float(roc_auc_score(y_te, p_off)), 4),
            "production_auc": round(float(roc_auc_score(y_te, p_prod)), 4),
            "offline_brier": round(float(brier_score_loss(y_te, p_off)), 4),
            "production_brier": round(float(brier_score_loss(y_te, p_prod)), 4),
            "rows_with_any_feature_differing_from_served": round(float(differs.any(axis=1).mean()), 4),
            "features_differing": {
                name: round(float(differs[:, k].mean()), 4) for k, name in enumerate(FEATURES) if differs[:, k].any()
            },
        }
        for k in ("auc", "brier"):
            methods[mode][f"{k}_gap"] = round(methods[mode][f"offline_{k}"] - methods[mode][f"production_{k}"], 4)

    # How late each source becomes visible, as measured from the data.
    fresh = {}
    for name, s in world.sources.items():
        lag = (s["avail"] - s["ts"]) / 3_600
        fresh[name] = {"median_hours": round(float(np.median(lag)), 2), "max_hours": round(float(lag.max()), 2)}

    lat_us = np.array(lat) * 1e6
    return {
        "customers": world.customers,
        "events": {k: len(v["ts"]) for k, v in world.sources.items()},
        "label_rows": {"train": len(tr), "test": len(te), "positive_rate": round(float(lab["y"].mean()), 4)},
        "methods": methods,
        "freshness": fresh,
        "offline_join": {
            "rows": len(lab["t"]),
            "seconds": round(join_s, 4),
            "rows_per_s": round(len(lab["t"]) / join_s),
        },
        "online": {
            "reads": len(lat),
            "p50_us": round(float(np.percentile(lat_us, 50)), 1),
            "p99_us": round(float(np.percentile(lat_us, 99)), 1),
            "events_ingested": store.ingested,
        },
    }
