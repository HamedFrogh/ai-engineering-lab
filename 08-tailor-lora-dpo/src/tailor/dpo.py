"""Direct Preference Optimization (Rafailov et al. 2023) on a LoRA adapter, with a reward we can compute.

The goal is a "cheerful" Shakespeare: completions that use more warm words (love, joy, gentle...) and fewer
dark ones (death, blood, woe...). A real system would get preferences from people or a reward model; here a
word-list scorer stands in for both, so every number is reproducible offline.

Pipeline: sample K completions per prompt from the base model, score them, keep (best, worst) when they
differ, then train the adapter on

    loss = -log sigmoid( beta * [ (logp_pol(chosen) - logp_ref(chosen)) - (logp_pol(rejected) - logp_ref(rejected)) ] )

The reference is the frozen base, so no separate reward model or PPO loop is needed.
"""

from __future__ import annotations

import re
import time

import numpy as np

from . import decode
from . import lora as L
from .model import Model, forward, softmax
from .model import backward as model_backward
from .train import Adam, cosine

POSITIVE = set(
    [
        "love",
        "loves",
        "loving",
        "lov'd",
        "beloved",
        "good",
        "sweet",
        "sweetest",
        "fair",
        "joy",
        "joyful",
        "gentle",
        "kind",
        "grace",
        "gracious",
        "happy",
        "happiness",
        "dear",
        "peace",
        "honour",
        "honest",
        "noble",
        "true",
        "bless",
        "blessed",
        "heaven",
        "merry",
        "smile",
        "hope",
        "friend",
        "friends",
        "gold",
        "bright",
        "delight",
        "comfort",
        "mercy",
    ]
)
NEGATIVE = set(
    [
        "death",
        "die",
        "dies",
        "dead",
        "kill",
        "killed",
        "blood",
        "bloody",
        "hate",
        "curse",
        "cursed",
        "foul",
        "grief",
        "woe",
        "fear",
        "villain",
        "war",
        "poison",
        "tears",
        "slain",
        "murder",
        "grave",
        "sorrow",
        "wretch",
        "wretched",
        "traitor",
        "hell",
        "despair",
        "sick",
        "weep",
        "plague",
    ]
)


def reward(text: str) -> float:
    ws = re.findall(r"[a-z']+", text.lower())
    return float(sum(w in POSITIVE for w in ws) - sum(w in NEGATIVE for w in ws))


def speakers(text: str, n: int, seed: int = 0) -> list[str]:
    names = sorted({m.group(1) for m in re.finditer(r"^([A-Z][A-Z ]{2,20}):$", text, re.M)})
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    return names[:n]


def sample(
    params: dict, model: Model, prompts: list[str], length: int, temperature: float = 1.0, seed: int = 0
) -> list[str]:
    """Sample ``length`` characters after each prompt (KV-cached, rows grouped by prompt length)."""
    rng = np.random.default_rng(seed)

    def pick(logits, rows):
        pr = softmax(logits / temperature)
        u = rng.random(len(rows))
        return (pr.cumsum(-1) < u[:, None]).sum(-1).clip(0, model.cfg.vocab - 1)

    ids = decode.run(params, model.cfg, [model.tok.encode(p) for p in prompts], length, pick)
    return ["".join(model.tok.chars[c] for c in o) for o in ids]


def build_pairs(params: dict, model: Model, prompts: list[str], k: int, length: int, seed: int = 0):
    """K samples per prompt from the reference; returns (prompt, chosen, rejected, margin) where scores differ."""
    rep = [p for p in prompts for _ in range(k)]
    outs = sample(params, model, rep, length, seed=seed)
    pairs = []
    for i, p in enumerate(prompts):
        group = outs[i * k : (i + 1) * k]
        scores = [reward(o) for o in group]
        hi, lo = int(np.argmax(scores)), int(np.argmin(scores))
        if scores[hi] > scores[lo]:
            pairs.append((p, group[hi], group[lo], scores[hi] - scores[lo]))
    return pairs


def encode(model: Model, items: list[tuple[str, str]]):
    tok = model.tok
    seqs = [(tok.encode(p), tok.encode(c)) for p, c in items]
    t = max(len(p) + len(c) for p, c in seqs) - 1
    n = len(seqs)
    x = np.zeros((n, t), np.int64)
    y = np.zeros((n, t), np.int64)
    w = np.zeros((n, t), np.float32)
    for i, (p, c) in enumerate(seqs):
        s = (p + c)[: t + 1]
        x[i, : len(s) - 1] = s[:-1]
        y[i, : len(s) - 1] = s[1:]
        w[i, len(p) - 1 : len(s) - 1] = 1
    return x, y, w


def seq_logp(params: dict, cfg, x, y, w):
    """Sum of log-probabilities of the completion tokens (w marks them)."""
    logits, _, cache = forward(params, cfg, x)
    pr = softmax(logits)
    lp = np.log(np.take_along_axis(pr, y[..., None], -1)[..., 0] + 1e-12)
    return (lp * w).sum(1), pr, cache


def loss_and_grads(ref: dict, ad: dict, lc: L.LoRAConfig, cfg, x, y, w, beta: float):
    """Rows [0, n) are chosen and [n, 2n) rejected, for the same prompts. Returns loss, z, adapter grads."""
    n = len(x) // 2
    ref_lp, _, _ = seq_logp(ref, cfg, x, y, w)
    eff = L.merge(ref, ad, lc)
    pol_lp, pr, cache = seq_logp(eff, cfg, x, y, w)
    d = pol_lp - ref_lp
    z = beta * (d[:n] - d[n:])
    sig = 1 / (1 + np.exp(-z))
    loss = float(np.mean(np.logaddexp(0, -z)))
    coef = np.concatenate([-beta * (1 - sig), beta * (1 - sig)]) / n  # dLoss / d logp per sequence
    onehot = np.zeros_like(pr)
    np.put_along_axis(onehot, y[..., None], 1.0, -1)
    dlogits = (coef[:, None, None] * (onehot - pr) * w[..., None]).astype(np.float32)
    return loss, z, L.adapter_grads(model_backward(eff, cfg, cache, dlogits), ad, lc)


def train(
    model: Model,
    ref: dict,
    pairs,
    lc: L.LoRAConfig,
    beta: float = 0.1,
    steps: int = 200,
    lr: float = 2e-3,
    batch_size: int = 16,
    seed: int = 0,
    log=None,
):
    rng = np.random.default_rng(seed)
    ad = L.init_adapter(ref, lc, seed)
    opt = Adam(ad, lr)
    hist = {"loss": [], "acc": [], "margin": []}
    t0 = time.perf_counter()
    for s in range(steps):
        idx = rng.integers(0, len(pairs), batch_size)
        items = [(pairs[i][0], pairs[i][1]) for i in idx] + [(pairs[i][0], pairs[i][2]) for i in idx]
        x, y, w = encode(model, items)
        loss, z, g = loss_and_grads(ref, ad, lc, model.cfg, x, y, w, beta)
        opt.step(ad, g, cosine(s, steps, lr))
        hist["loss"].append(loss)
        hist["acc"].append(float((z > 0).mean()))
        hist["margin"].append(float(z.mean() / beta))
        if log and (s % 25 == 0 or s == steps - 1):
            log(f"step {s:4d}  loss {loss:.3f}  pref-acc {(z > 0).mean():.2f}")
    return ad, {**hist, "seconds": time.perf_counter() - t0}


def diversity(texts: list[str]) -> float:
    """Distinct words / total words: falls if the policy collapses onto repeating a few reward words."""
    ws = [w for t in texts for w in re.findall(r"[a-z']+", t.lower())]
    return len(set(ws)) / max(1, len(ws))


_VOCAB: set[str] | None = None


def fluency(texts: list[str]) -> float:
    """Share of generated words that are real words of the corpus: falls when the policy drifts into gibberish."""
    global _VOCAB
    if _VOCAB is None:
        from .tasks import DATA

        _VOCAB = set(re.findall(r"[a-z']+", DATA.read_text().lower()))
    ws = [w for t in texts for w in re.findall(r"[a-z']+", t.lower())]
    return sum(w in _VOCAB for w in ws) / max(1, len(ws))
