"""Run every detector over several simulated worlds, write the report, and check the gates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import pipeline as P
from . import sage as S

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
MODELS = ("rule", "gbm_tabular", "gbm_graph_features", "gbm_propagated", "graphsage", "ensemble")
LABELS = {
    "rule": "Rule: device sharing + signup burst",
    "gbm_tabular": "Gradient boosting, account features",
    "gbm_graph_features": "+ hand-made graph features",
    "gbm_propagated": "+ neighbour-averaged features (SIGN)",
    "graphsage": "Relational GraphSAGE (NumPy)",
    "ensemble": "GraphSAGE + SIGN, rank average",
}
GATES = {
    "ensemble_min_pr_auc_gain_over_tabular": 0.15,
    "graphsage_min_camouflaged_recall_gain": 0.25,
    "ensemble_min_precision_in_budget": 0.8,
    "graphsage_beats_tabular_every_seed": True,
}


def run(seeds=(0, 1, 2), log=print) -> dict:
    per_seed = []
    example = None
    for seed in seeds:
        s = P.make_split(seed)
        r = P.run_all(s, S.SageConfig(seed=seed))
        ev = {m: P.evaluate(s, r["scores"][m]) for m in MODELS}
        per_seed.append(
            {
                "seed": seed,
                "metrics": ev,
                "seconds": r["seconds"],
                "sage_val_pr_auc": r["sage"]["info"]["best_val_pr_auc"],
                "test_accounts": len(s.test),
                "test_fraud": int(s.y_true[s.test].sum()),
            }
        )
        if log:
            log(f"seed {seed}: " + ", ".join(f"{m} {ev[m]['pr_auc']:.3f}" for m in MODELS))
        if seed == seeds[0]:
            example = _example(s, r)
    summary = {}
    for m in MODELS:
        keys = per_seed[0]["metrics"][m]
        summary[m] = {
            k: {
                "mean": float(np.mean([p["metrics"][m][k] for p in per_seed])),
                "std": float(np.std([p["metrics"][m][k] for p in per_seed])),
            }
            for k in keys
        }
    w = P.make_split(seeds[0]).world
    data = {
        "accounts": int(w.n),
        "fraud_share": float(w.is_fraud.mean()),
        "rings": int(w.ring.max() + 1),
        "camouflaged_share_of_fraud": float(w.camouflaged.sum() / w.is_fraud.sum()),
        "device_links": len(w.device_edges),
        "transfers": len(w.transfers),
    }
    return {
        "data": data,
        "summary": summary,
        "per_seed": per_seed,
        "example": example,
        "settings": {
            "cutoff_day": P.CUTOFF_DAY,
            "unreported_share": P.UNREPORTED,
            "review_budget": P.REVIEW_BUDGET,
            "seeds": list(seeds),
        },
    }


def _example(s: P.Split, r: dict) -> dict:
    """The largest suspected ring in the review queue, as an analyst would see it."""
    sc = r["scores"]["ensemble"]
    group = P.flagged_rings(s, sc)[0]
    w = s.world
    return {
        "accounts": len(group),
        "truly_fraud": int(w.is_fraud[group].sum()),
        "camouflaged": int(w.camouflaged[group].sum()),
        "same_true_ring": int(np.bincount(w.ring[group][w.ring[group] >= 0]).max()) if w.is_fraud[group].any() else 0,
        "shared_device_links": int(s.rel["device"][group][:, group].sum() / 2),
        "transfer_links": int(s.rel["transfer"][group][:, group].sum() / 2),
        "joined_within_days": float(np.ptp(w.created[group])),
        "gbm_tabular_scores": np.round(r["scores"]["gbm_tabular"][group], 3).tolist(),
        "ensemble_scores": np.round(sc[group], 3).tolist(),
    }


def check(rep: dict) -> list[str]:
    s, g = rep["summary"], GATES
    fails = []
    gain = s["ensemble"]["pr_auc"]["mean"] - s["gbm_tabular"]["pr_auc"]["mean"]
    if gain < g["ensemble_min_pr_auc_gain_over_tabular"]:
        fails.append(f"ensemble PR-AUC gain over tabular only {gain:.3f}")
    camo = (
        s["graphsage"]["camouflaged_recall_at_1pct_fpr"]["mean"]
        - s["gbm_tabular"]["camouflaged_recall_at_1pct_fpr"]["mean"]
    )
    if camo < g["graphsage_min_camouflaged_recall_gain"]:
        fails.append(f"GraphSAGE finds only {camo:.3f} more camouflaged fraud")
    if s["ensemble"]["precision_in_review_budget"]["mean"] < g["ensemble_min_precision_in_budget"]:
        fails.append("review queue precision too low")
    for p in rep["per_seed"]:
        if p["metrics"]["graphsage"]["pr_auc"] <= p["metrics"]["gbm_tabular"]["pr_auc"]:
            fails.append(f"GraphSAGE loses to tabular on seed {p['seed']}")
    return fails


def markdown(rep: dict) -> str:
    s, d, ex = rep["summary"], rep["data"], rep["example"]
    st = rep["settings"]
    lines = [
        "# Sentinel report",
        "",
        f"{d['accounts']:,} accounts, {d['fraud_share']:.1%} fraud in {d['rings']} rings, "
        f"{d['camouflaged_share_of_fraud']:.0%} of ring members camouflaged; {d['device_links']:,} device links, "
        f"{d['transfers']:,} transfers. Train on accounts that joined before day {st['cutoff_day']} "
        f"({st['unreported_share']:.0%} of their fraud not reported yet); test on everyone who joined after. "
        f"Mean ± std over seeds {st['seeds']}.",
        "",
        f"| Detector | PR-AUC | Recall at 1% false positives | Camouflaged fraud caught at 1% FP | "
        f"Precision of top {st['review_budget']} | Fraud in top {st['review_budget']} |",
        "|---|---|---|---|---|---|",
    ]
    for m in MODELS:
        r = s[m]

        def f(k, pct=False, r=r):
            v = r[k]
            return f"{v['mean']:.0%} ± {v['std']:.0%}" if pct else f"{v['mean']:.3f} ± {v['std']:.3f}"

        lines.append(
            f"| {LABELS[m]} | {f('pr_auc')} | {f('recall_at_1pct_fpr', True)} | "
            f"{f('camouflaged_recall_at_1pct_fpr', True)} | {f('precision_in_review_budget', True)} | "
            f"{f('recall_in_review_budget', True)} |"
        )
    lines += [
        "",
        "## The largest suspected ring in the review queue (seed 0)",
        "",
        f"- {ex['accounts']} accounts, {ex['truly_fraud']} truly fraud ({ex['camouflaged']} camouflaged), "
        f"{ex['same_true_ring']} from the same real ring",
        f"- {ex['shared_device_links']} shared-device links and {ex['transfer_links']} transfer links among them; "
        f"all joined within {ex['joined_within_days']:.1f} days",
        f"- account-only model scores: {ex['gbm_tabular_scores']}",
        f"- graph ensemble scores (rank): {ex['ensemble_scores']}",
        "",
    ]
    return "\n".join(lines)


def write(rep: dict) -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "report.json").write_text(json.dumps(rep, indent=2))
    (ARTIFACTS / "report.md").write_text(markdown(rep))
