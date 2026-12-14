"""Benchmarks and correctness checks. Writes artifacts/report.json and artifacts/report.md."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from .engine import Engine, generate_naive
from .model import Model, forward
from .sampling import SamplingParams
from .speculative import SpecStats, generate_plain, generate_speculative
from .train import DATA

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"

GATES = {
    "correctness.logits_max_abs_diff": ("<=", 1e-4),
    "correctness.greedy_agreement": (">=", 1.0),
    "kv_cache.speedup_vs_naive": (">=", 3.0),
    "batching.gain_vs_one_at_a_time": (">=", 1.2),
    "online.mean_latency_cut": (">=", 0.2),
    "online.ttft_cut": (">=", 0.5),
    "memory.kv_saving": (">=", 0.3),
    "prefix.prefill_token_cut": (">=", 0.5),
    "prefix.ttft_cut": (">=", 0.2),
    "speculative.tokens_per_target_call": (">=", 2.0),
    "speculative.speedup": (">=", 1.0),
}


def load_models(art: Path | None = None) -> tuple[Model, Model]:
    art = art or ARTIFACTS
    return Model.load(art / "target.npz"), Model.load(art / "draft.npz")


def text_prompts(model: Model, n: int, seed: int, lo: int, hi: int) -> list[list[int]]:
    """Slices of the held-out tenth of Tiny Shakespeare, each starting at a line start."""
    text = DATA.read_text()
    held = text[int(0.9 * len(text)) :]
    starts = [i + 1 for i, c in enumerate(held[:-200]) if c == "\n"]
    rng = np.random.default_rng(seed)
    out = []
    for s in rng.choice(starts, n, replace=False):
        out.append(model.tok.encode(held[s : s + int(rng.integers(lo, hi + 1))]))
    return out


def _r(x: float, d: int = 4) -> float:
    return round(float(x), d)


def correctness(target: Model, draft: Model, quick: bool) -> dict:
    ps = text_prompts(target, 4 if quick else 8, 1, 20, 60)
    eng = Engine(target, num_blocks=128, block_size=16, max_seqs=4, max_batched_tokens=24, record_logits=True)
    seqs = [eng.add_request(p, SamplingParams(max_tokens=24)) for p in ps]
    eng.run()
    worst = 0.0
    for s in seqs:
        full, _, _ = forward(target.params, target.cfg, np.asarray(s.tokens)[None])
        worst = max(worst, float(np.abs(np.stack(s.logits) - full[0, s.prompt_len - 1 : -1]).max()))

    sp = SamplingParams(max_tokens=24 if quick else 40)
    ps = text_prompts(target, 4 if quick else 10, 2, 16, 48)
    ref = [generate_naive(target, p, sp) for p in ps]
    modes = {}
    for name, kw in {
        "continuous": dict(policy="continuous"),
        "static": dict(policy="static"),
        "no_prefix_cache": dict(prefix_cache=False),
        "chunked_prefill_8": dict(max_batched_tokens=8),
        "tight_pool_preempting": dict(num_blocks=8),
    }.items():
        e = Engine(target, num_blocks=kw.pop("num_blocks", 128), max_seqs=6, **kw)
        ss = [e.add_request(p, sp) for p in ps]
        e.run()
        modes[name] = {
            "same": sum(s.output == r for s, r in zip(ss, ref, strict=True)),
            "preemptions": e.stats.preemptions,
        }
    modes["speculative_k4"] = {
        "same": sum(generate_speculative(target, draft, p, sp, k=4) == r for p, r in zip(ps, ref, strict=True))
    }
    agree = min(m["same"] for m in modes.values()) / len(ps)
    return {"logits_max_abs_diff": worst, "greedy_agreement": agree, "requests": len(ps), "modes": modes}


def kv_cache(target: Model, quick: bool) -> dict:
    p = text_prompts(target, 1, 3, 32, 32)[0]
    sp = SamplingParams(max_tokens=32 if quick else 64)

    def best(fn, reps=3):
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
        return min(ts)

    naive = best(lambda: generate_naive(target, p, sp), 1 if quick else 2)
    cached = best(lambda: generate_plain(target, p, sp))

    def one_engine():
        e = Engine(target, num_blocks=16)
        e.add_request(p, sp)
        e.run()

    paged = best(one_engine)
    n = sp.max_tokens
    return {
        "prompt_tokens": len(p),
        "new_tokens": n,
        "naive_tokens_per_s": _r(n / naive, 1),
        "kv_cached_tokens_per_s": _r(n / cached, 1),
        "paged_engine_tokens_per_s": _r(n / paged, 1),
        "speedup_vs_naive": _r(naive / cached, 2),
    }


def workload(target: Model, n: int, seed: int) -> list[tuple[list[int], int]]:
    rng = np.random.default_rng(seed)
    ps = text_prompts(target, n, seed, 16, 64)
    gens = rng.choice([8, 16, 32, 64], n, p=[0.4, 0.3, 0.2, 0.1])
    return [(p, int(min(g, target.cfg.ctx - len(p)))) for p, g in zip(ps, gens, strict=True)]


def _serve(target: Model, reqs, **kw) -> tuple[Engine, list, float]:
    e = Engine(target, **kw)
    t0 = time.perf_counter()
    seqs = [e.add_request(p, SamplingParams(max_tokens=g)) for p, g in reqs]
    e.run()
    return e, seqs, time.perf_counter() - t0


def _latency(seqs) -> dict:
    lat = np.array([s.finish_time - s.arrival for s in seqs])
    ttft = np.array([s.first_token_time - s.arrival for s in seqs])
    return {
        "mean_latency_s": _r(lat.mean(), 3),
        "p95_latency_s": _r(np.percentile(lat, 95), 3),
        "mean_ttft_s": _r(ttft.mean(), 3),
    }


def batching(target: Model, quick: bool) -> tuple[dict, dict]:
    """Offline: every request is queued at t=0, which measures raw throughput."""
    reqs = workload(target, 24 if quick else 48, 4)
    out_tokens = sum(g for _, g in reqs)
    res, engines = {}, {}
    for name, kw in {
        "one_at_a_time": dict(max_seqs=1),
        "static_batch_16": dict(max_seqs=16, policy="static"),
        "continuous_16": dict(max_seqs=16, policy="continuous"),
    }.items():
        e, seqs, wall = _serve(target, reqs, num_blocks=256, **kw)
        engines[name] = (e, seqs)
        res[name] = {
            "wall_s": _r(wall, 2),
            "output_tokens_per_s": _r(out_tokens / wall, 1),
            "engine_steps": e.stats.steps,
            "mean_tokens_per_step": _r(np.mean(e.stats.batch_tokens), 1),
            **_latency(seqs),
        }
    summary = {
        "requests": len(reqs),
        "output_tokens": out_tokens,
        "policies": res,
        "gain_vs_one_at_a_time": _r(
            res["continuous_16"]["output_tokens_per_s"] / res["one_at_a_time"]["output_tokens_per_s"], 2
        ),
        "continuous_vs_static": _r(
            res["continuous_16"]["output_tokens_per_s"] / res["static_batch_16"]["output_tokens_per_s"], 2
        ),
    }
    e, seqs = engines["continuous_16"]
    per_token = e.kv_bytes_per_block // e.bs
    lens = np.array([len(x.tokens) for x in seqs])
    paged = (np.ceil(lens / e.bs) * e.bs).mean() * per_token
    contiguous = target.cfg.ctx * per_token
    memory = {
        "kv_bytes_per_token": int(per_token),
        "block_size": e.bs,
        "mean_final_length": _r(lens.mean(), 1),
        "contiguous_bytes_per_seq": int(contiguous),
        "paged_bytes_per_seq": int(paged),
        "kv_saving": _r(1 - paged / contiguous, 3),
        "peak_blocks_used": e.stats.peak_blocks,
        "seqs_per_mb_contiguous": _r(2**20 / contiguous, 1),
        "seqs_per_mb_paged": _r(2**20 / paged, 1),
    }
    return summary, memory


def step_cost_model(target: Model, reqs) -> tuple[float, float]:
    """Fit step time = a + b * tokens in the step, from a timed continuous-batching run on this machine."""
    best: dict[int, float] = {}
    for _ in range(2):
        e = Engine(target, num_blocks=256, max_seqs=16)
        for p, g in reqs:
            e.add_request(p, SamplingParams(max_tokens=g))
        while e.has_work():
            t = time.perf_counter()
            e.step()
            dt, n = time.perf_counter() - t, e.stats.batch_tokens[-1]
            best[n] = min(best.get(n, np.inf), dt)
    b, a = np.polyfit(list(best), list(best.values()), 1)
    return max(float(a), 1e-5), max(float(b), 1e-7)


def online(target: Model, quick: bool, load: float = 0.8) -> dict:
    """Requests arrive one by one (Poisson) at 80% of capacity. Static batching makes a new request wait for
    the whole running batch to finish; continuous batching lets it join at the next step.

    Time is simulated with a step cost model fitted on this machine (a fixed cost per step plus a cost per
    token), so the comparison does not wobble with CPU noise; the engine does the real work at every step."""
    reqs = workload(target, 32 if quick else 64, 8)
    a, b = step_cost_model(target, reqs[:24])
    e = Engine(target, num_blocks=256, max_seqs=16)
    for p, g in reqs:
        e.add_request(p, SamplingParams(max_tokens=g))
    e.run()
    capacity = len(reqs) / sum(a + b * n for n in e.stats.batch_tokens)  # requests per second, continuous
    rate = load * capacity
    gaps = np.random.default_rng(9).exponential(1 / rate, len(reqs))
    arrivals = np.cumsum(gaps) - gaps[0]
    res = {}
    for name, policy in (("static_batch_16", "static"), ("continuous_16", "continuous")):
        e = Engine(target, num_blocks=256, max_seqs=16, policy=policy)
        first: dict[int, int] = {}
        last: dict[int, int] = {}

        def seen(seq, _tok, first=first, last=last, e=e):
            first.setdefault(seq.sid, e.stats.steps - 1)  # steps already counts this one
            last[seq.sid] = e.stats.steps - 1

        ends, vt, i, sids = [], 0.0, 0, []
        while i < len(reqs) or e.has_work():
            while i < len(reqs) and arrivals[i] <= vt:
                sids.append(e.add_request(reqs[i][0], SamplingParams(max_tokens=reqs[i][1]), on_token=seen).sid)
                i += 1
            if e.has_work():
                e.step()
                vt += a + b * e.stats.batch_tokens[-1]
                ends.append(vt)
            else:
                vt = float(arrivals[i])
        lat = np.array([ends[last[s]] - arrivals[j] for j, s in enumerate(sids)])
        ttft = np.array([ends[first[s]] - arrivals[j] for j, s in enumerate(sids)])
        res[name] = {
            "mean_latency_s": _r(lat.mean(), 3),
            "p95_latency_s": _r(np.percentile(lat, 95), 3),
            "mean_ttft_s": _r(ttft.mean(), 3),
            "steps": e.stats.steps,
        }
    st, c = res["static_batch_16"], res["continuous_16"]
    return {
        "requests": len(reqs),
        "load": load,
        "arrival_rate_per_s": _r(rate, 2),
        "step_cost_ms": {"per_step": _r(a * 1e3, 3), "per_token": _r(b * 1e3, 4)},
        "policies": res,
        "mean_latency_cut": _r(1 - c["mean_latency_s"] / st["mean_latency_s"], 3),
        "p95_latency_cut": _r(1 - c["p95_latency_s"] / st["p95_latency_s"], 3),
        "ttft_cut": _r(1 - c["mean_ttft_s"] / st["mean_ttft_s"], 3),
    }


def prefix(target: Model, quick: bool) -> dict:
    """A chat-style workload: every request starts with the same "system prompt" (the play's opening lines).
    One request warms the server first; then a burst arrives. With the cache on, the burst skips the prefix."""
    text = DATA.read_text()
    header = target.tok.encode(text[:96])
    qs = text_prompts(target, 16 if quick else 32, 6, 8, 24)
    reqs = [([*header, *q], 16) for q in qs]
    res = {}
    for name, on in (("off", False), ("on", True)):
        e = Engine(target, num_blocks=256, max_seqs=8, prefix_cache=on)
        e.add_request([*header, *target.tok.encode("\nFirst Citizen:\n")], SamplingParams(max_tokens=4))
        e.run()
        before = (e.stats.prefill_tokens, e.stats.prefix_hit_tokens)
        t0 = time.perf_counter()
        seqs = [e.add_request(p, SamplingParams(max_tokens=g)) for p, g in reqs]
        e.run()
        res[name] = {
            "wall_s": _r(time.perf_counter() - t0, 2),
            "prefill_tokens_computed": e.stats.prefill_tokens - before[0],
            "prefix_hit_tokens": e.stats.prefix_hit_tokens - before[1],
            **_latency(seqs),
        }
    prompt_tokens = sum(len(p) for p, _ in reqs)
    return {
        "requests": len(reqs),
        "shared_prefix_tokens": len(header),
        "prompt_tokens": prompt_tokens,
        "hit_rate": _r(res["on"]["prefix_hit_tokens"] / prompt_tokens, 3),
        "runs": res,
        "prefill_token_cut": _r(1 - res["on"]["prefill_tokens_computed"] / res["off"]["prefill_tokens_computed"], 3),
        "ttft_cut": _r(1 - res["on"]["mean_ttft_s"] / res["off"]["mean_ttft_s"], 3),
        "wall_cut": _r(1 - res["on"]["wall_s"] / res["off"]["wall_s"], 3),
    }


def speculative(target: Model, draft: Model, quick: bool, reps: int = 3) -> dict:
    """Single-request decoding, plain vs speculative. Each timing is the fastest of `reps` interleaved runs,
    because sub-millisecond steps on a shared CPU are noisy."""
    ps = text_prompts(target, 4 if quick else 10, 7, 16, 32)
    n = 48 if quick else 96
    rows = {}
    for mode, temp in (("greedy", 0.0), ("sampled_t0.8", 0.8)):
        sp = SamplingParams(max_tokens=n, temperature=temp, seed=1)
        best = {"plain": np.inf, **{k: np.inf for k in (2, 4, 6)}}
        stats = {}
        for _ in range(reps):
            t = time.perf_counter()
            for p in ps:
                generate_plain(target, p, sp)
            best["plain"] = min(best["plain"], time.perf_counter() - t)
            for k in (2, 4, 6):
                st = SpecStats()
                t = time.perf_counter()
                for p in ps:
                    generate_speculative(target, draft, p, sp, k=k, stats=st)
                best[k] = min(best[k], time.perf_counter() - t)
                stats[k] = st
        for k in (2, 4, 6):
            rows[f"{mode}_k{k}"] = {
                "acceptance": _r(stats[k].acceptance, 3),
                "tokens_per_target_call": _r(stats[k].tokens_per_target_call, 2),
                "tokens_per_s": _r(len(ps) * n / best[k], 1),
                "baseline_tokens_per_s": _r(len(ps) * n / best["plain"], 1),
                "speedup": _r(best["plain"] / best[k], 2),
            }
    best_k = max((k for k in rows if k.startswith("greedy")), key=lambda k: rows[k]["speedup"])
    return {
        "requests": len(ps),
        "new_tokens_each": n,
        "draft_params": int(sum(v.size for v in draft.params.values())),
        "target_params": int(sum(v.size for v in target.params.values())),
        "runs": rows,
        "best": best_k,
        "speedup": rows[best_k]["speedup"],
        "tokens_per_target_call": rows[best_k]["tokens_per_target_call"],
    }


def run(quick: bool = False, log=print) -> dict:
    target, draft = load_models()
    report = {"quick": quick, "machine": f"{platform.machine()}, {platform.python_version()}, numpy {np.__version__}"}
    log("correctness...")
    report["correctness"] = correctness(target, draft, quick)
    log("kv cache...")
    report["kv_cache"] = kv_cache(target, quick)
    log("batching...")
    report["batching"], report["memory"] = batching(target, quick)
    log("online arrivals...")
    report["online"] = online(target, quick)
    log("prefix cache...")
    report["prefix"] = prefix(target, quick)
    log("speculative decoding...")
    report["speculative"] = speculative(target, draft, quick)
    report["models"] = {
        name: json.loads((ARTIFACTS / f"{name}_training.json").read_text())["history"][-1]
        for name in ("target", "draft")
    }
    report["gates"] = check_gates(report)
    return report


def get(report: dict, path: str):
    for part in path.split("."):
        report = report[part]
    return report


def check_gates(report: dict) -> dict:
    out = {}
    for path, (op, limit) in GATES.items():
        v = get(report, path)
        out[path] = {"value": v, "limit": f"{op} {limit}", "pass": bool(v <= limit if op == "<=" else v >= limit)}
    return out


def render_markdown(r: dict) -> str:
    b, m, p, s, k, c = r["batching"], r["memory"], r["prefix"], r["speculative"], r["kv_cache"], r["correctness"]
    o = r["online"]
    lines = [
        "# Ember benchmark report",
        "",
        f"Machine: {r['machine']}. {'Quick run.' if r['quick'] else 'Full run.'} Timings are wall clock on a CPU.",
        "",
        "## Correctness",
        "",
        f"- Largest gap between engine logits and a full recompute: {c['logits_max_abs_diff']:.1e}",
        f"- Greedy outputs identical to the no-cache baseline in every mode: {c['greedy_agreement']:.0%} "
        f"of {c['requests']} requests",
        "",
        "## KV cache",
        "",
        f"No cache: {k['naive_tokens_per_s']} tok/s. KV cache: {k['kv_cached_tokens_per_s']} tok/s "
        f"(**{k['speedup_vs_naive']}x**). Paged engine, one request: {k['paged_engine_tokens_per_s']} tok/s.",
        "",
        f"## Batching ({b['requests']} requests arriving together, {b['output_tokens']} output tokens)",
        "",
        "| policy | tok/s | mean latency | p95 latency | mean TTFT | steps |",
        "|---|---|---|---|---|---|",
    ]
    for name, v in b["policies"].items():
        lines.append(
            f"| {name} | {v['output_tokens_per_s']} | {v['mean_latency_s']} s | {v['p95_latency_s']} s | "
            f"{v['mean_ttft_s']} s | {v['engine_steps']} |"
        )
    lines += [
        "",
        f"Batching 16 at a time: **{b['gain_vs_one_at_a_time']}x** the throughput of one at a time. With every "
        f"request queued up front, continuous and static batching finish at about the same rate "
        f"({b['continuous_vs_static']}x): the step count drops but each step does more work.",
        "",
        f"## Requests arriving over time ({o['requests']} requests, Poisson, {o['load']:.0%} of capacity)",
        "",
        f"Simulated clock from a step cost model fitted on this machine: {o['step_cost_ms']['per_step']} ms per "
        f"step plus {o['step_cost_ms']['per_token']} ms per token.",
        "",
        "| policy | mean latency | p95 latency | mean TTFT |",
        "|---|---|---|---|",
        *[
            f"| {name} | {v['mean_latency_s']} s | {v['p95_latency_s']} s | {v['mean_ttft_s']} s |"
            for name, v in o["policies"].items()
        ],
        "",
        f"Continuous batching: mean latency down **{o['mean_latency_cut']:.0%}**, p95 down "
        f"**{o['p95_latency_cut']:.0%}**, time to first token down **{o['ttft_cut']:.0%}**.",
        "",
        "## Paged KV memory",
        "",
        f"A contiguous cache reserves {m['contiguous_bytes_per_seq']:,} bytes per sequence for the full context. "
        f"Paged blocks of {m['block_size']} tokens use {m['paged_bytes_per_seq']:,} on this workload "
        f"(**{m['kv_saving']:.0%} less**), so {m['seqs_per_mb_paged']} sequences fit in 1 MB instead of "
        f"{m['seqs_per_mb_contiguous']}.",
        "",
        f"## Prefix cache ({p['requests']} requests sharing a {p['shared_prefix_tokens']}-token prefix)",
        "",
        "| prefix cache | prefill tokens computed | mean TTFT | wall |",
        "|---|---|---|---|",
        *[
            f"| {name} | {v['prefill_tokens_computed']} | {v['mean_ttft_s']} s | {v['wall_s']} s |"
            for name, v in p["runs"].items()
        ],
        "",
        f"Prefill work down **{p['prefill_token_cut']:.0%}**, time to first token down **{p['ttft_cut']:.0%}**.",
        "",
        f"## Speculative decoding ({s['draft_params']:,}-parameter draft, {s['target_params']:,}-parameter target)",
        "",
        "| run | acceptance | tokens per target pass | tok/s | baseline tok/s | speedup |",
        "|---|---|---|---|---|---|",
    ]
    for name, v in s["runs"].items():
        lines.append(
            f"| {name} | {v['acceptance']:.0%} | {v['tokens_per_target_call']} | {v['tokens_per_s']} | "
            f"{v['baseline_tokens_per_s']} | {v['speedup']}x |"
        )
    lines += ["", "## Gates", "", "| check | value | limit | |", "|---|---|---|---|"]
    for path, g in r["gates"].items():
        lines.append(f"| {path} | {g['value']} | {g['limit']} | {'pass' if g['pass'] else 'FAIL'} |")
    return "\n".join(lines) + "\n"


def write(report: dict, out: Path | None = None) -> None:
    out = out or ARTIFACTS
    (out / "report.json").write_text(json.dumps(report, indent=1))
    (out / "report.md").write_text(render_markdown(report))
