"""Speculative decoding: a small draft model guesses k tokens, the big model checks them all in one pass.

Acceptance follows Leviathan et al. (2023) and Chen et al. (2023): keep draft token x with probability
min(1, p(x) / q(x)); on the first rejection, draw from max(0, p - q) renormalised; if every guess is kept,
draw one bonus token from p. The output has exactly the target model's distribution, and in greedy mode
it is exactly the target model's greedy output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Model, attend
from .sampling import SamplingParams, draw, probs


class DenseRunner:
    """One sequence with a contiguous KV cache that can be rolled back."""

    def __init__(self, model: Model):
        c = model.cfg
        self.m = model
        self.k = np.zeros((c.layers, c.ctx, c.heads, c.head_dim), np.float32)
        self.v = np.zeros_like(self.k)
        self.n = 0
        self.calls = 0

    def feed(self, tokens: list[int]) -> np.ndarray:
        """Append tokens; return logits after each of them."""
        m, n0, t = self.m, self.n, len(tokens)
        pos = np.arange(n0, n0 + t)
        x = m.embed(np.asarray(tokens), pos)
        kp = np.arange(n0 + t)
        for i in range(m.cfg.layers):
            q, k, v = m.layer_qkv(i, x)
            self.k[i, n0 : n0 + t], self.v[i, n0 : n0 + t] = k, v
            x = m.layer_out(i, x, attend(q, self.k[i, : n0 + t], self.v[i, : n0 + t], pos, kp))
        self.n += t
        self.calls += 1
        return m.head(x)

    def truncate(self, n: int) -> None:
        self.n = min(self.n, n)


@dataclass
class SpecStats:
    target_calls: int = 0
    draft_calls: int = 0
    proposed: int = 0
    accepted: int = 0
    emitted: int = 0

    @property
    def acceptance(self) -> float:
        return self.accepted / max(self.proposed, 1)

    @property
    def tokens_per_target_call(self) -> float:
        return self.emitted / max(self.target_calls, 1)


def generate_plain(model: Model, prompt: list[int], sp: SamplingParams) -> list[int]:
    """Ordinary KV-cached decoding, one sequence: the baseline speculative decoding has to beat."""
    r, rng, ids = DenseRunner(model), np.random.default_rng(sp.seed), list(prompt)
    logits = r.feed(ids)[-1]
    while True:
        tok = draw(probs(logits, sp), rng) if sp.temperature > 0 else int(np.argmax(logits))
        ids.append(tok)
        if len(ids) - len(prompt) >= sp.max_tokens or len(ids) >= model.cfg.ctx:
            return ids[len(prompt) :]
        logits = r.feed([tok])[-1]


def generate_speculative(
    target: Model, draft: Model, prompt: list[int], sp: SamplingParams, k: int = 4, stats: SpecStats | None = None
) -> list[int]:
    assert target.tok.chars == draft.tok.chars, "draft and target must share a vocabulary"
    st = stats if stats is not None else SpecStats()
    T, D = DenseRunner(target), DenseRunner(draft)
    rng, ids, ctx = np.random.default_rng(sp.seed), list(prompt), target.cfg.ctx
    while len(ids) - len(prompt) < sp.max_tokens and len(ids) < ctx:
        left = sp.max_tokens - (len(ids) - len(prompt))
        kk = max(0, min(k, left - 1, ctx - len(ids) - 1))
        # the draft guesses kk tokens, first catching up on whatever it has not seen
        guesses, qs = [], []
        if kk:
            q_logits = D.feed(ids[D.n :])[-1]
            for j in range(kk):
                q = probs(q_logits, sp)
                guesses.append(draw(q, rng))
                qs.append(q)
                if j < kk - 1:
                    q_logits = D.feed([guesses[-1]])[-1]
        # one target pass scores the last real token and every guess
        p_all = [probs(lg, sp) for lg in T.feed(ids[T.n :] + guesses)[-(kk + 1) :]]
        out, n_ok = [], 0
        for g, q, p in zip(guesses, qs, p_all, strict=False):
            if rng.random() < min(1.0, p[g] / q[g]):
                out.append(g)
                n_ok += 1
                continue
            resid = np.maximum(p - q, 0)
            out.append(draw(resid if resid.sum() > 0 else p, rng))
            break
        else:
            out.append(draw(p_all[kk], rng))
        st.proposed += kk
        st.accepted += n_ok
        st.emitted += len(out)
        ids.extend(out)
        # roll both caches back to tokens that are now part of the sequence
        T.truncate(len(ids) - 1)
        D.truncate(len(ids) - len(out) + n_ok)
    st.target_calls += T.calls
    st.draft_calls += D.calls
    return ids[len(prompt) : len(prompt) + sp.max_tokens]
