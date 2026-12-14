import numpy as np
from conftest import prompts

from ember.engine import generate_naive
from ember.model import forward
from ember.sampling import SamplingParams, probs
from ember.speculative import SpecStats, generate_plain, generate_speculative


def test_greedy_speculative_equals_greedy_target(target, draft):
    sp = SamplingParams(max_tokens=20)
    st = SpecStats()
    for k in (1, 3, 6):
        for p in prompts(5, seed=4):
            assert generate_speculative(target, draft, p, sp, k=k, stats=st) == generate_naive(target, p, sp)
    assert 0 < st.acceptance < 1  # the models disagree sometimes, so both paths are exercised


def test_self_speculation_accepts_everything(target):
    sp = SamplingParams(max_tokens=20, temperature=1.0, seed=3)
    st = SpecStats()
    out = generate_speculative(target, target, prompts(1)[0], sp, k=4, stats=st)
    assert st.acceptance == 1.0 and len(out) == 20
    assert st.tokens_per_target_call == 20 / st.target_calls


def test_sampled_speculative_keeps_the_target_distribution(target, draft):
    """Chi-square test on the distribution of the first two generated tokens over many seeds."""
    prompt = prompts(1, seed=8, lo=10, hi=11)[0]
    sp = SamplingParams(max_tokens=2, temperature=1.0)
    logits, _, _ = forward(target.params, target.cfg, np.asarray(prompt)[None])
    p = probs(logits[0, -1], sp)
    n = 4000
    counts = np.zeros(len(p))
    for seed in range(n):
        counts[generate_speculative(target, draft, prompt, SamplingParams(2, 1.0, 0, seed), k=3)[0]] += 1
    expected = p * n
    keep = expected >= 5
    chi2 = ((counts[keep] - expected[keep]) ** 2 / expected[keep]).sum()
    dof = keep.sum() - 1
    assert chi2 < dof + 4 * np.sqrt(2 * dof), (chi2, dof)  # roughly a 4-sigma bound
    # and the draft really is different, so this is not a trivial pass
    dl, _, _ = forward(_draft := draft.params, draft.cfg, np.asarray(prompt)[None])
    assert np.abs(probs(dl[0, -1], sp) - p).sum() > 0.3


def test_plain_decoding_matches_naive(target):
    for sp in (SamplingParams(15), SamplingParams(15, 0.8, 5, 11)):
        for pr in prompts(3, seed=6):
            assert generate_plain(target, pr, sp) == generate_naive(target, pr, sp)
