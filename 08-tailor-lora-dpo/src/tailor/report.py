"""Turn the experiment results into report.json / report.md, add the serving benchmark, and check gates."""

from __future__ import annotations

import json
import time

import numpy as np

from . import lora as L
from . import tasks as T
from .experiments import ADAPTERS, ARTIFACTS, base_model, test_sets
from .serve import AdapterPool, generate, generate_merged

GATES = {
    "task_adapters_min_exact_match": 0.85,
    "base_max_exact_match": 0.05,
    "lora_max_trainable_pct": 10.0,
    "qlora_max_exact_match_drop": 0.05,
    "int8_max_bytes_ratio": 0.35,
    "pooled_matches_merged": 1.0,
    "pooled_max_memory_ratio": 0.40,
    "dpo_min_reward_gain": 0.15,
    "dpo_min_fluency_ratio": 0.9,
    "dpo_max_val_loss_increase": 0.1,
}


def load_pool() -> tuple[AdapterPool, object]:
    m = base_model()
    pool = AdapterPool(m.params)
    for name in ("upper", "reverse", "drop", "cheerful"):
        path = ADAPTERS / f"{name}.npz"
        if path.exists():
            ad, lc, _ = L.load_adapter(path)
            pool.add(name, ad, lc)
    return pool, m


def serving_bench(per_adapter: int = 16, repeats: int = 3) -> dict:
    """A mixed batch (each task adapter plus plain base requests): pooled single pass vs one merged copy per adapter."""
    pool, m = load_pool()
    _, te = T.words()
    rng = np.random.default_rng(0)
    reqs = []
    for name in ("upper", "reverse", "drop", None):
        for w in rng.choice(te, per_adapter, replace=False):
            reqs.append((name, T.prompt(name or "upper", str(w))))
    order = rng.permutation(len(reqs))
    reqs = [reqs[i] for i in order]
    pooled_t, merged_t = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        a = generate(pool, m, reqs)
        pooled_t.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        b = generate_merged(pool, m, reqs)
        merged_t.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    ad, lc = pool.adapters["upper"]
    L.merge(pool.base, ad, lc)
    merge_ms = 1000 * (time.perf_counter() - t0)
    return {
        "requests": len(reqs),
        "adapters_in_batch": 3,
        "pooled_matches_merged": float(np.mean([x == y for x, y in zip(a, b, strict=False)])),
        "pooled_seconds": min(pooled_t),
        "merged_seconds": min(merged_t),
        "merge_ms_per_adapter": merge_ms,
        "pooled_bytes": pool.pooled_bytes(),
        "merged_bytes": pool.merged_bytes(),
        "adapters_loaded": len(pool.adapters),
    }


def build(exp: dict | None = None) -> dict:
    exp = exp or json.loads((ARTIFACTS / "experiments.json").read_text())
    base = exp["baseline"]
    sft = {k: v for k, v in exp.items() if k.startswith(("lora_", "full_", "qlora_"))}
    dpo = {k: v for k, v in exp.items() if k.startswith("dpo_")}
    shipped = next(v for v in dpo.values() if v.get("save"))
    full = sft["full_reverse"]
    r8 = sft["lora_reverse_r8"]
    q8 = sft["qlora_reverse_r8"]
    serve = serving_bench()
    rep = {
        "base": base,
        "sft": sft,
        "dpo": dpo,
        "serving": serve,
        "summary": {
            "base_exact_match": base["exact_match"],
            "adapter_exact_match": {t: sft[f"lora_{t}_r8"]["exact_match"] for t in T.TASKS},
            "lora_trainable_pct": r8["trainable_pct"],
            "lora_optimizer_bytes": r8["optimizer_bytes"],
            "full_optimizer_bytes": full["optimizer_bytes"],
            "lora_val_loss_increase": r8["lm_val_loss"] - base["lm_val_loss"],
            "full_val_loss_increase": full["lm_val_loss"] - base["lm_val_loss"],
            "qlora_exact_match_drop": r8["exact_match"] - q8["exact_match"],
            "int8_bytes_ratio": base["int8_bytes"] / base["fp32_bytes"],
            "pooled_memory_ratio": serve["pooled_bytes"] / serve["merged_bytes"],
            "pooled_speedup": serve["merged_seconds"] / serve["pooled_seconds"],
            "dpo_reward_before": base["dpo_base"]["reward"],
            "dpo_reward_after": shipped["after"]["reward"],
            "dpo_fluency_ratio": shipped["after"]["fluency"] / base["dpo_base"]["fluency"],
            "dpo_val_loss_increase": shipped["after"]["lm_val_loss"] - base["lm_val_loss"],
            "best_of_k_reward": base["best_of_k"]["reward"],
        },
    }
    return rep


def check(rep: dict) -> list[str]:
    s, g = rep["summary"], GATES
    fails = []

    def need(ok, msg):
        if not ok:
            fails.append(msg)

    for t, em in s["adapter_exact_match"].items():
        need(em >= g["task_adapters_min_exact_match"], f"{t} adapter exact match {em:.2f}")
    for t, em in s["base_exact_match"].items():
        need(em <= g["base_max_exact_match"], f"base already solves {t} ({em:.2f})")
    need(s["lora_trainable_pct"] <= g["lora_max_trainable_pct"], "LoRA trains too many parameters")
    need(s["qlora_exact_match_drop"] <= g["qlora_max_exact_match_drop"], "int8 base hurt the adapter")
    need(s["int8_bytes_ratio"] <= g["int8_max_bytes_ratio"], "int8 base is not small enough")
    need(rep["serving"]["pooled_matches_merged"] >= g["pooled_matches_merged"], "pooled serving differs from merged")
    need(s["pooled_memory_ratio"] <= g["pooled_max_memory_ratio"], "pooled serving uses too much memory")
    need(s["dpo_reward_after"] - s["dpo_reward_before"] >= g["dpo_min_reward_gain"], "DPO did not raise the reward")
    need(s["dpo_fluency_ratio"] >= g["dpo_min_fluency_ratio"], "DPO broke the language (reward hacking)")
    need(s["dpo_val_loss_increase"] <= g["dpo_max_val_loss_increase"], "DPO drifted too far from the base")
    return fails


def markdown(rep: dict) -> str:
    s, b, sft, sv = rep["summary"], rep["base"], rep["sft"], rep["serving"]
    lines = [
        "# Tailor report",
        "",
        "## Task adapters (LoRA rank 8, 900 steps each)",
        "",
        "| Task | Base exact match | With adapter |",
        "|---|---|---|",
    ]
    for t in T.TASKS:
        lines.append(f"| {t} | {s['base_exact_match'][t]:.0%} | {s['adapter_exact_match'][t]:.0%} |")
    lines += [
        "",
        "## LoRA vs full fine-tuning on `reverse`",
        "",
        "| Run | Trainable params | Optimizer state | Exact match | Shakespeare val loss | Seconds |",
        "|---|---|---|---|---|---|",
        f"| base (no tuning) | 0 | 0 | {b['exact_match']['reverse']:.0%} | {b['lm_val_loss']:.3f} | 0 |",
    ]
    for k in (
        "lora_reverse_r1",
        "lora_reverse_r2",
        "lora_reverse_r8",
        "lora_reverse_r32",
        "lora_reverse_r32_rs",
        "qlora_reverse_r8",
        "full_reverse",
    ):
        r = sft[k]
        lines.append(
            f"| {k} | {r['trainable_params']:,} ({r['trainable_pct']:.2f}%) | "
            f"{r['optimizer_bytes'] / 1e6:.2f} MB | {r['exact_match']:.0%} | {r['lm_val_loss']:.3f} | "
            f"{r['seconds']:.0f} |"
        )
    lines += [
        "",
        f"int8 base: {b['int8_bytes'] / 1e6:.2f} MB vs {b['fp32_bytes'] / 1e6:.2f} MB fp32 "
        f"({s['int8_bytes_ratio']:.0%}); val loss {b['lm_val_loss_int8']:.3f} vs {b['lm_val_loss']:.3f}.",
        "",
        "## Serving many adapters on one base",
        "",
        f"- {sv['requests']} mixed requests across {sv['adapters_in_batch']} adapters plus plain base requests",
        f"- outputs identical to merged weights: {sv['pooled_matches_merged']:.0%}",
        f"- one pooled pass {sv['pooled_seconds']:.2f} s vs one merged copy per adapter "
        f"{sv['merged_seconds']:.2f} s ({s['pooled_speedup']:.2f}x)",
        f"- memory: {sv['pooled_bytes'] / 1e6:.2f} MB pooled vs {sv['merged_bytes'] / 1e6:.2f} MB merged copies "
        f"({s['pooled_memory_ratio']:.0%})",
        f"- merging one adapter into the weights takes {sv['merge_ms_per_adapter']:.1f} ms",
        "",
        "## DPO alignment (reward: warm words minus dark words per 64 characters)",
        "",
        "| Policy | Mean reward | Share positive | Real-word rate | Shakespeare val loss |",
        "|---|---|---|---|---|",
        f"| base | {b['dpo_base']['reward']:.2f} | {b['dpo_base']['positive_rate']:.0%} | "
        f"{b['dpo_base']['fluency']:.2f} | {b['lm_val_loss']:.3f} |",
    ]
    for v in rep["dpo"].values():
        a = v["after"]
        lines.append(
            f"| DPO beta={v['beta']} | {a['reward']:.2f} | {a['positive_rate']:.0%} | "
            f"{a['fluency']:.2f} | {a['lm_val_loss']:.3f} |"
        )
    bk = b["best_of_k"]
    lines += [
        f"| base, best of {bk['k']} samples | {bk['reward']:.2f} | | {bk['fluency']:.2f} | |",
        "",
        "Sample after DPO:",
        "",
        "```",
        next(v for v in rep["dpo"].values() if v.get("save"))["after"]["samples"][0],
        "```",
        "",
    ]
    return "\n".join(lines)


def write(rep: dict) -> None:
    (ARTIFACTS / "report.json").write_text(json.dumps(rep, indent=2))
    (ARTIFACTS / "report.md").write_text(markdown(rep))


def quick_check() -> dict:
    """What CI re-measures from the shipped adapters, without retraining (about a minute)."""
    pool, m = load_pool()
    from .train import exact_match

    tests = test_sets()
    em = {}
    for t in T.TASKS:
        ad, lc = pool.adapters[t]
        em[t] = exact_match(L.merge(m.params, ad, lc), m, tests[t][:100])
    sv = serving_bench(per_adapter=8, repeats=1)
    return {
        "exact_match": em,
        "pooled_matches_merged": sv["pooled_matches_merged"],
        "pooled_memory_ratio": sv["pooled_bytes"] / sv["merged_bytes"],
    }
