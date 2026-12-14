import numpy as np
import pytest
from conftest import prompts

from ember.engine import BlockManager, Engine, OutOfBlocks, generate_naive
from ember.model import forward
from ember.sampling import SamplingParams
from ember.speculative import DenseRunner, generate_plain

GREEDY = SamplingParams(max_tokens=12)


def run(engine, ps, sp=GREEDY):
    seqs = [engine.add_request(p, sp) for p in ps]
    engine.run()
    return [s.output for s in seqs]


def test_engine_logits_match_full_forward(target):
    """Chunked prefill mixed with other sequences, then decode: KV-cached logits equal a full recompute."""
    eng = Engine(target, num_blocks=64, block_size=4, max_seqs=4, max_batched_tokens=7, record_logits=True)
    seqs = [eng.add_request(p, GREEDY) for p in prompts(4, seed=3)]
    eng.run()
    for s in seqs:
        full, _, _ = forward(target.params, target.cfg, np.asarray(s.tokens)[None])
        got = np.stack(s.logits)
        assert np.abs(got - full[0, s.prompt_len - 1 : -1]).max() < 1e-4


def test_dense_runner_matches_forward(target):
    ids = prompts(1, seed=5, lo=30, hi=31)[0]
    r = DenseRunner(target)
    got = np.concatenate([r.feed(ids[:10]), r.feed(ids[10:11]), r.feed(ids[11:])])
    full, _, _ = forward(target.params, target.cfg, np.asarray(ids)[None])
    assert np.abs(got - full[0]).max() < 1e-4


@pytest.mark.parametrize(
    "kw",
    [
        dict(policy="continuous"),
        dict(policy="static"),
        dict(policy="continuous", prefix_cache=False),
        dict(policy="continuous", max_batched_tokens=5),
        dict(policy="continuous", num_blocks=14, block_size=4),  # tight pool: forces preemption
    ],
)
def test_greedy_output_is_the_same_in_every_mode(target, kw):
    ps = prompts(8, seed=1)
    want = [generate_naive(target, p, GREEDY) for p in ps]
    base = dict(num_blocks=64, block_size=4, max_seqs=4, max_batched_tokens=64)
    eng = Engine(target, **{**base, **kw})
    assert run(eng, ps) == want
    assert eng.blocks.num_used == 0, "every page goes back to the pool"
    if kw.get("num_blocks") == 14:
        assert eng.stats.preemptions > 0


def test_sampled_output_does_not_depend_on_batching(target):
    sp = SamplingParams(max_tokens=10, temperature=0.9, top_k=8, seed=7)
    ps = prompts(6, seed=2)
    want = [generate_plain(target, p, sp) for p in ps]
    for kw in (dict(max_seqs=1), dict(max_seqs=6), dict(num_blocks=14, block_size=4)):
        eng = Engine(target, **{**dict(num_blocks=64, block_size=4, max_batched_tokens=64), **kw})
        assert run(eng, ps, sp) == want


def test_prefix_cache_reuses_pages_and_skips_prefill(target):
    shared = prompts(1, seed=9, lo=20, hi=21)[0]
    ps = [[*shared, i % 5, i * 3 % 7] for i in range(6)]
    on = Engine(target, num_blocks=64, block_size=4, max_seqs=1)
    off = Engine(target, num_blocks=64, block_size=4, max_seqs=1, prefix_cache=False)
    assert run(on, ps) == run(off, ps)
    assert off.stats.prefix_hit_tokens == 0
    assert on.stats.prefix_hit_tokens == 5 * 20  # five full blocks of 4, for every request after the first
    assert on.stats.prefill_tokens == off.stats.prefill_tokens - 5 * 20


def test_context_limit_and_validation(target):
    eng = Engine(target, num_blocks=64, block_size=4)
    s = eng.add_request([1] * 60, SamplingParams(max_tokens=50))
    eng.run()
    assert len(s.tokens) == target.cfg.ctx and s.finish_reason == "context"
    with pytest.raises(ValueError):
        eng.add_request([], GREEDY)
    with pytest.raises(ValueError):
        eng.add_request([1] * 64, GREEDY)


def test_request_bigger_than_the_pool_is_an_error(target):
    eng = Engine(target, num_blocks=2, block_size=4)
    eng.add_request([1] * 20, GREEDY)
    with pytest.raises(RuntimeError):
        eng.run()


def test_block_manager_refcounts_and_lru():
    bm = BlockManager(3)
    a, b = bm.allocate(), bm.allocate()
    bm.register(a, 111)
    bm.release(a)
    assert bm.num_free == 2 and bm.lookup(111) == a  # cached page comes back with its contents
    assert bm.lookup(111) == a and bm.ref[a] == 2  # shared by two sequences
    bm.release(a)
    bm.release(a)
    bm.release(b)
    bm.allocate()
    bm.allocate()
    c = bm.allocate()  # free list empty: evicts the cached page
    assert c == a and bm.lookup(111) is None
    with pytest.raises(OutOfBlocks):
        bm.allocate()


def test_streaming_callback_sees_every_token(target):
    eng = Engine(target, num_blocks=64, block_size=4)
    seen = []
    s = eng.add_request(prompts(1)[0], GREEDY, on_token=lambda seq, t: seen.append(t))
    eng.run()
    assert seen == s.output and s.first_token_time <= s.finish_time
