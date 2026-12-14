"""End to end: simulate, train, evaluate offline, benchmark the index, run the A/B test, check the gates.

Every number in the README comes from ``run``; CI runs it and fails if a gate is missed.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import ann, experiment
from .metrics import coverage, ndcg_at_k, novelty, recall_at_k, truth_sets
from .rank import Context, Ranker, recommend, training_set
from .world import Log, make_world, simulate_history, split_by_time

PROJECT = Path(__file__).resolve().parents[2]
ARTIFACTS = PROJECT / "artifacts"

GATES = {
    "ranker_ndcg_lift_vs_als_min": 0.05,  # relative
    "als_ndcg_vs_popularity_min": 2.0,  # ratio
    "ann_recall_at_10_min": 0.95,
    "ann_scanned_fraction_max": 0.05,
    "ann_bytes_per_item_max": 16,
    "ab_p_value_max": 0.05,
    "cuped_variance_reduction_min": 0.2,
    "aa_false_positive_rate_max": 0.08,
    "offline_online_agree_min": 1,
}


@dataclass
class Config:
    users: int = 6000
    items: int = 2000
    ranker_users: int = 3000
    factors: int = 16
    alpha: float = 5.0
    reg: float = 1.0
    als_iters: int = 10
    ann_items: int = 100_000
    ann_queries: int = 500
    nprobe: int = 8
    aa_splits: int = 1000
    seed: int = 7


def _cat(*logs: Log) -> Log:
    return Log(*(np.concatenate([getattr(lg, f) for lg in logs]) for f in ("users", "items", "times")))


def run(cfg: Config, out: Path, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    als_params = {"factors": cfg.factors, "alpha": cfg.alpha, "reg": cfg.reg, "iters": cfg.als_iters}

    log("1/6 simulating users, a catalogue and their watch history")
    world = make_world(cfg.users, cfg.items, seed=cfg.seed)
    history = simulate_history(world, seed=cfg.seed + 1)
    split = split_by_time(history)
    users = np.arange(world.n_users)

    log("2/6 training retrievers and the ranker (ranker labels: each user's next watches)")
    ctx_train = Context.build(split.train, world.n_users, world.n_items, world.item_genre, als_params)
    val_truth = truth_sets(split.val.users, split.val.items, world.n_users)
    rank_users = np.random.default_rng(cfg.seed).choice(world.n_users, cfg.ranker_users, replace=False)
    x, y = training_set(ctx_train, rank_users, val_truth)
    ranker = Ranker.fit(x, y)

    log("3/6 offline evaluation on everyone's most recent watches")
    ctx = Context.build(_cat(split.train, split.val), world.n_users, world.n_items, world.item_genre, als_params)
    test_truth = truth_sets(split.test.users, split.test.items, world.n_users)
    counts = ctx.pop.counts
    seen_all = ctx.x
    from .retrieval import top_k

    recs = {
        "Popularity": top_k(ctx.pop.score(users), 10, seen_all, users),
        "Co-watch (item-to-item)": top_k(ctx.knn.score(users), 10, seen_all, users),
        "ALS": np.stack([recommend(ctx, None, ctx.profile(u), 10) for u in users]),
    }
    start = time.perf_counter()
    recs["ALS + ranker"] = np.stack([recommend(ctx, ranker, ctx.profile(u), 10) for u in users])
    rank_ms = 1000 * (time.perf_counter() - start) / len(users)
    n_watched = np.asarray(seen_all.sum(axis=1)).ravel()
    light = n_watched <= np.quantile(n_watched, 0.25)
    offline = {}
    for name, r in recs.items():
        offline[name] = {
            "recall@10": round(recall_at_k(r, test_truth, 10), 4),
            "ndcg@10": round(ndcg_at_k(r, test_truth, 10), 4),
            "ndcg@10_light_users": round(ndcg_at_k(r[light], [test_truth[u] for u in users[light]], 10), 4),
            "coverage": round(coverage(r, world.n_items, 10), 4),
            "novelty_bits": round(novelty(r, counts, 10), 3),
        }
    cand_recall = float(
        np.mean([len(set(ctx.candidates(ctx.profile(u)).tolist()) & test_truth[u]) / len(test_truth[u]) for u in users])
    )

    log("4/6 benchmarking the IVF-PQ index on a 100,000-item catalogue")
    items, queries = ann.synthetic_catalogue(cfg.ann_items, n_queries=cfg.ann_queries)
    start = time.perf_counter()
    index = ann.IVFPQ.build(items)
    build_s = time.perf_counter() - start
    start = time.perf_counter()
    exact = ann.exact_top_k(items, queries, 10)
    exact_ms = 1000 * (time.perf_counter() - start) / len(queries)
    sweep = []
    for nprobe in (2, 4, 8, 16):
        start = time.perf_counter()
        found, scanned = index.search(queries, 10, nprobe=nprobe)
        ms = 1000 * (time.perf_counter() - start) / len(queries)
        pq_only, _ = index.search(queries, 10, nprobe=nprobe, refine=0)
        sweep.append({
            "nprobe": nprobe, "recall@10": round(ann.recall(found, exact), 4),
            "recall@10_pq_only": round(ann.recall(pq_only, exact), 4),
            "scanned": round(scanned, 4), "ms_per_query": round(ms, 3),
        })  # fmt: skip
    chosen = next(s for s in sweep if s["nprobe"] == cfg.nprobe)
    ann_report = {
        "items": cfg.ann_items, "dim": int(items.shape[1]), "build_seconds": round(build_s, 2),
        "bytes_per_item_codes": index.code_bytes() / cfg.ann_items, "bytes_per_item_float32": items.shape[1] * 4,
        "exact_ms_per_query": round(exact_ms, 3), "nprobe": cfg.nprobe, "sweep": sweep, **chosen,
    }  # fmt: skip

    log("5/6 A/B test: ALS slate vs re-ranked slate, on the simulated users")
    full = Context.build(_cat(split.train, split.val, split.test), world.n_users, world.n_items, world.item_genre,
                         als_params)  # fmt: skip
    control = np.stack([recommend(full, None, full.profile(u), 10) for u in users])
    treatment = np.stack([recommend(full, ranker, full.profile(u), 10) for u in users])
    ab = experiment.ab_test(world, control, treatment, seed=cfg.seed)
    aa = experiment.aa_false_positive_rate(world, control, splits=cfg.aa_splits, seed=cfg.seed)

    log("6/6 saving the production model (trained on all history)")
    full.save(out / "model.npz")
    ranker.save(out / "ranker.npz")

    report = {
        "users": world.n_users,
        "items": world.n_items,
        "watches": len(history.users),
        "ranker_training_rows": len(y),
        "ranker_weights": ranker.weights(),
        "candidate_recall": round(cand_recall, 4),
        "ranker_ms_per_user": round(rank_ms, 3),
        "offline": offline,
        "ann": ann_report,
        "ab": ab,
        "aa_false_positive_rate": aa,
        "config": asdict(cfg),
    }
    report["gates"] = check_gates(report)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "report.md").write_text(render_markdown(report))
    return report


def check_gates(r: dict) -> dict:
    off = r["offline"]
    offline_lift = off["ALS + ranker"]["ndcg@10"] / off["ALS"]["ndcg@10"] - 1
    checks = {
        "ranker_ndcg_lift_vs_als_min": round(offline_lift, 4),
        "als_ndcg_vs_popularity_min": round(off["ALS"]["ndcg@10"] / off["Popularity"]["ndcg@10"], 3),
        "ann_recall_at_10_min": r["ann"]["recall@10"],
        "ann_scanned_fraction_max": r["ann"]["scanned"],
        "ann_bytes_per_item_max": r["ann"]["bytes_per_item_codes"],
        "ab_p_value_max": r["ab"]["cuped"]["p_value"],
        "cuped_variance_reduction_min": r["ab"]["cuped_variance_reduction"],
        "aa_false_positive_rate_max": max(r["aa_false_positive_rate"]["plain"], r["aa_false_positive_rate"]["cuped"]),
        "offline_online_agree_min": int(np.sign(offline_lift) == np.sign(r["ab"]["cuped"]["lift"])),
    }
    out = {}
    for name, value in checks.items():
        limit = GATES[name]
        ok = value <= limit if name.endswith("_max") else value >= limit
        out[name] = {"value": value, "limit": limit, "passed": bool(ok)}
    return out


def render_markdown(r: dict) -> str:
    ab, a = r["ab"], r["ann"]
    lines = [
        "# Marquee report",
        "",
        f"{r['users']:,} simulated users, {r['items']:,} titles, {r['watches']:,} watches. Offline metrics are on each "
        "user's two most recent watches, which no model saw.",
        "",
        "## Offline",
        "",
        "| Model | Recall@10 | nDCG@10 | nDCG@10, lightest 25% of users | Catalogue coverage | Novelty (bits) |",
        "|---|---|---|---|---|---|",
    ]
    for name, m in r["offline"].items():
        lines.append(
            f"| {name} | {m['recall@10']:.2%} | {m['ndcg@10']:.4f} | {m['ndcg@10_light_users']:.4f} | "
            f"{m['coverage']:.1%} | {m['novelty_bits']} |"
        )
    lines += [
        "",
        f"Candidates (ALS 100 + co-watch 50 + popular 20) contain {r['candidate_recall']:.1%} of the next watches. "
        f"Re-ranking takes {r['ranker_ms_per_user']} ms per user.",
        "",
        "Ranker weights (standardised features): "
        + ", ".join(f"{k} {v:+}" for k, v in sorted(r["ranker_weights"].items(), key=lambda kv: -abs(kv[1]))),
        "",
        f"## IVF-PQ index ({a['items']:,} items, {a['dim']} dimensions)",
        "",
        f"Codes take {a['bytes_per_item_codes']:.0f} bytes per item instead of "
        f"{a['bytes_per_item_float32']} as float32. "
        f"Built in {a['build_seconds']} s. Exact search: {a['exact_ms_per_query']} ms per query (one BLAS call).",
        "",
        "| nprobe | Recall@10 (re-scored) | Recall@10 (codes only) | Catalogue scanned | ms per query |",
        "|---|---|---|---|---|",
    ]
    for s in a["sweep"]:
        lines.append(
            f"| {s['nprobe']} | {s['recall@10']:.1%} | {s['recall@10_pq_only']:.1%} | {s['scanned']:.2%} | "
            f"{s['ms_per_query']} |"
        )
    p, c = ab["plain"], ab["cuped"]
    lines += [
        "",
        f"## A/B test ({ab['users_per_arm']:,} users per arm, {ab['sessions']} sessions each)",
        "",
        "| Analysis | Clicks per user, control | Treatment | Lift | 95% CI | p | Users per arm for 80% power |",
        "|---|---|---|---|---|---|---|",
        f"| Plain | {p['control_mean']:.3f} | {p['treatment_mean']:.3f} | {p['lift']:+.1%} | "
        f"{p['ci_low']:+.1%} to {p['ci_high']:+.1%} | {p['p_value']:.2g} | {p['users_per_arm_for_80pct_power']:,} |",
        f"| CUPED | {c['control_mean']:.3f} | {c['treatment_mean']:.3f} | {c['lift']:+.1%} | "
        f"{c['ci_low']:+.1%} to {c['ci_high']:+.1%} | {c['p_value']:.2g} | {c['users_per_arm_for_80pct_power']:,} |",
        "",
        f"CUPED removed {ab['cuped_variance_reduction']:.0%} of the variance (pre-period correlation "
        f"{ab['pre_post_correlation']}). A/A check, {r['aa_false_positive_rate']['splits']} splits: "
        f"{r['aa_false_positive_rate']['plain']:.1%} significant without CUPED, "
        f"{r['aa_false_positive_rate']['cuped']:.1%} with (expected about 5%).",
        "",
        "## Gates",
        "",
        "| Gate | Value | Limit | |",
        "|---|---|---|---|",
    ]
    for name, g in r["gates"].items():
        lines.append(f"| {name} | {g['value']} | {g['limit']} | {'pass' if g['passed'] else 'FAIL'} |")
    return "\n".join(lines) + "\n"


def ship(out: Path) -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    for name in ("model.npz", "ranker.npz", "report.json", "report.md"):
        shutil.copy(out / name, ARTIFACTS / name)
