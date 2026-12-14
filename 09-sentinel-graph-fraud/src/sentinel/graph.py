"""The account graph: who shares a device with whom, and who sends money to whom."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .simulate import FEATURES, World

LOG_COLS = (
    "account_age_days",
    "n_devices",
    "transfers_out",
    "transfers_in",
    "mean_amount",
    "max_amount",
    "counterparties",
    "in_out_ratio",
)


def relations(w: World) -> dict[str, sp.csr_matrix]:
    """Binary, symmetric account x account adjacency for each relation (no self-loops)."""
    n = w.n
    d = w.device_edges
    inc = sp.csr_matrix((np.ones(len(d)), (d[:, 0], d[:, 1])), shape=(n, int(d[:, 1].max()) + 1))
    dev = (inc @ inc.T).tocsr()
    dev.setdiag(0)
    dev.eliminate_zeros()
    dev.data[:] = 1
    t = w.transfers[:, :2].astype(np.int64)
    tx = sp.csr_matrix((np.ones(len(t)), (t[:, 0], t[:, 1])), shape=(n, n))
    tx = ((tx + tx.T) > 0).astype(np.float64).tocsr()
    tx.setdiag(0)
    tx.eliminate_zeros()
    return {"device": dev, "transfer": tx}


def mean_operator(a: sp.csr_matrix) -> sp.csr_matrix:
    """Row-normalised adjacency: multiplying by it averages each node's neighbours (zero rows stay zero)."""
    deg = np.asarray(a.sum(1)).ravel()
    inv = np.where(deg > 0, 1 / np.maximum(deg, 1), 0)
    return sp.diags(inv) @ a


def node_features(w: World, fit_rows: np.ndarray | None = None) -> np.ndarray:
    """log1p the heavy-tailed columns, then standardise with statistics from ``fit_rows`` only."""
    x = w.X.copy()
    for c in LOG_COLS:
        j = FEATURES.index(c)
        x[:, j] = np.log1p(x[:, j])
    rows = np.arange(w.n) if fit_rows is None else fit_rows
    mu, sd = x[rows].mean(0), x[rows].std(0) + 1e-6
    return (x - mu) / sd


def graph_features(w: World, rel: dict[str, sp.csr_matrix]) -> tuple[np.ndarray, list[str]]:
    """What a fraud analyst would hand-engineer from the graph, for the gradient-boosting baseline."""
    dev, tx = rel["device"], rel["transfer"]
    created = w.created
    deg_dev = np.asarray(dev.sum(1)).ravel()
    deg_tx = np.asarray(tx.sum(1)).ravel()
    # accounts on my devices that joined within 3 days of me (a ring signs up in a burst)
    coo = dev.tocoo()
    close = np.abs(created[coo.row] - created[coo.col]) < 3
    burst = np.bincount(coo.row[close], minlength=w.n).astype(float)
    # how many of my transfer partners are new accounts, and how many share a device with someone else
    young = (120 - created) < 30
    young_partners = tx @ young.astype(float)
    shared_partners = tx @ (deg_dev > 0).astype(float)
    # two-hop reach through devices
    two_hop = np.asarray(((dev @ dev) > 0).sum(1)).ravel().astype(float)
    feats = np.column_stack([deg_dev, deg_tx, burst, young_partners, shared_partners, two_hop])
    names = [
        "device_neighbours",
        "transfer_neighbours",
        "device_signup_burst",
        "young_partners",
        "partners_sharing_devices",
        "device_two_hop",
    ]
    return feats, names
