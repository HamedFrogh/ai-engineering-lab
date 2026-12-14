"""Every experiment behind the report. Jobs run in parallel processes, one CPU thread each.

python -m tailor.experiments            # about 15 minutes on 4 cores; writes artifacts/
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import dpo as D
from . import lora as L
from . import tasks as T
from . import train as R
from .model import Model

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
ADAPTERS = ARTIFACTS / "adapters"
SFT_STEPS = 900
TEST_WORDS = 200
DPO_SETTINGS = {"batch_size": 16, "k": 6, "length": 64, "rounds": 6}


def base_model() -> Model:
    return Model.load(ARTIFACTS / "base.npz")


def test_sets() -> dict[str, list]:
    _, te = T.words()
    return {t: T.examples(t, te[:TEST_WORDS]) for t in T.TASKS}


def dpo_prompts() -> tuple[list[str], list[str]]:
    names = D.speakers(T.DATA.read_text(), 10**6)
    cut = int(len(names) * 0.8)
    return [n + ":\n" for n in names[:cut]], [n + ":\n" for n in names[cut:]]


def _sft_job(spec: dict) -> dict:
    m = base_model()
    tr, _ = T.words()
    task = spec["task"]
    pairs = T.examples(task, tr)
    base = m.params
    if spec.get("int8"):
        base = L.dequantize(L.quantize(m.params))
    if spec["kind"] == "full":
        params, info = R.sft_full(m, base, pairs, SFT_STEPS, lr=spec["lr"])
        trainable = L.n_params(params)
        ad = None
    else:
        lc = L.LoRAConfig(
            rank=spec["rank"], alpha=16.0 if spec.get("rslora") else 2.0 * spec["rank"], rslora=bool(spec.get("rslora"))
        )
        ad, info = R.sft_lora(m, base, pairs, lc, SFT_STEPS, lr=spec["lr"])
        params = L.merge(base, ad, lc)
        trainable = L.n_params(ad)
        if spec.get("save"):
            L.save_adapter(ADAPTERS / f"{task}.npz", ad, lc, {"task": task, "kind": "sft", "steps": SFT_STEPS})
    out = {
        **spec,
        "exact_match": R.exact_match(params, m, test_sets()[task]),
        "lm_val_loss": R.lm_val_loss(params, m),
        "trainable_params": trainable,
        "trainable_pct": 100 * trainable / L.n_params(m.params),
        "optimizer_bytes": info["optimizer_bytes"],
        "seconds": round(info["seconds"], 1),
        "final_loss": float(np.mean(info["loss"][-20:])),
    }
    if ad is not None:
        out["adapter_bytes"] = L.nbytes(ad)
    return out


def _dpo_eval(params: dict, m: Model, prompts: list[str]) -> dict:
    outs = D.sample(params, m, prompts, DPO_SETTINGS["length"], seed=7)
    return {
        "reward": float(np.mean([D.reward(o) for o in outs])),
        "positive_rate": float(np.mean([D.reward(o) > 0 for o in outs])),
        "diversity": D.diversity(outs),
        "fluency": D.fluency(outs),
        "lm_val_loss": R.lm_val_loss(params, m),
        "samples": outs[:4],
    }


def _dpo_job(spec: dict) -> dict:
    m = base_model()
    tr, te = dpo_prompts()
    s = DPO_SETTINGS
    t0 = time.perf_counter()
    pairs = D.build_pairs(m.params, m, tr * s["rounds"], s["k"], s["length"], seed=1)
    pair_seconds = time.perf_counter() - t0
    lc = L.LoRAConfig(rank=8, alpha=16.0)
    ad, info = D.train(
        m, m.params, pairs, lc, beta=spec["beta"], steps=spec["steps"], lr=spec["lr"], batch_size=s["batch_size"]
    )
    if spec.get("save"):
        meta = {"kind": "dpo", "beta": spec["beta"], "lr": spec["lr"], "steps": spec["steps"]}
        L.save_adapter(ADAPTERS / "cheerful.npz", ad, lc, meta)
    ev = te * 4
    return {
        **spec,
        "pairs": len(pairs),
        "prompts": len(tr) * s["rounds"],
        "pair_seconds": round(pair_seconds, 1),
        "seconds": round(info["seconds"], 1),
        "final_pref_acc": float(np.mean(info["acc"][-20:])),
        "after": _dpo_eval(L.merge(m.params, ad, lc), m, ev),
    }


def _baseline_job(_: dict) -> dict:
    """The untuned base on every task, plus best-of-K sampling as the no-training alternative to DPO."""
    m = base_model()
    _, te = dpo_prompts()
    ev = te * 4
    k = DPO_SETTINGS["k"]
    rep = [p for p in ev for _ in range(k)]
    outs = D.sample(m.params, m, rep, DPO_SETTINGS["length"], seed=11)
    best = [max(outs[i * k : (i + 1) * k], key=D.reward) for i in range(len(ev))]
    q = L.quantize(m.params)
    return {
        "exact_match": {t: R.exact_match(m.params, m, ex) for t, ex in test_sets().items()},
        "lm_val_loss": R.lm_val_loss(m.params, m),
        "lm_val_loss_int8": R.lm_val_loss(L.dequantize(q), m),
        "params": L.n_params(m.params),
        "fp32_bytes": L.nbytes(m.params),
        "int8_bytes": L.nbytes(q),
        "dpo_base": _dpo_eval(m.params, m, ev),
        "best_of_k": {
            "k": k,
            "reward": float(np.mean([D.reward(o) for o in best])),
            "diversity": D.diversity(best),
            "fluency": D.fluency(best),
        },
    }


JOBS = [
    ("baseline", _baseline_job, {}),
    ("dpo_gentle", _dpo_job, {"beta": 0.5, "lr": 3e-4, "steps": 150, "save": True}),
    ("dpo_medium", _dpo_job, {"beta": 0.2, "lr": 5e-4, "steps": 120}),
    ("dpo_strong", _dpo_job, {"beta": 0.1, "lr": 1e-3, "steps": 120}),
    ("lora_upper_r8", _sft_job, {"kind": "lora", "task": "upper", "rank": 8, "lr": 5e-3, "save": True}),
    ("lora_reverse_r8", _sft_job, {"kind": "lora", "task": "reverse", "rank": 8, "lr": 5e-3, "save": True}),
    ("lora_drop_r8", _sft_job, {"kind": "lora", "task": "drop", "rank": 8, "lr": 5e-3, "save": True}),
    ("full_reverse", _sft_job, {"kind": "full", "task": "reverse", "lr": 1e-3}),
    ("lora_reverse_r1", _sft_job, {"kind": "lora", "task": "reverse", "rank": 1, "lr": 5e-3}),
    ("lora_reverse_r2", _sft_job, {"kind": "lora", "task": "reverse", "rank": 2, "lr": 5e-3}),
    ("lora_reverse_r32", _sft_job, {"kind": "lora", "task": "reverse", "rank": 32, "lr": 5e-3}),
    ("lora_reverse_r32_rs", _sft_job, {"kind": "lora", "task": "reverse", "rank": 32, "lr": 5e-3, "rslora": True}),
    ("qlora_reverse_r8", _sft_job, {"kind": "lora", "task": "reverse", "rank": 8, "lr": 5e-3, "int8": True}),
]


def _run(job):
    name, fn, spec = job
    t0 = time.perf_counter()
    out = fn(spec)
    print(f"done {name} in {time.perf_counter() - t0:.0f}s", flush=True)
    return name, out


def main(workers: int | None = None) -> dict:
    ADAPTERS.mkdir(parents=True, exist_ok=True)
    workers = workers or os.cpu_count() or 2
    with ProcessPoolExecutor(workers) as ex:
        results = dict(ex.map(_run, JOBS))
    path = ARTIFACTS / "experiments.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"wrote {path}")
    return results


if __name__ == "__main__":
    main()
