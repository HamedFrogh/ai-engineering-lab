import numpy as np
import pytest

from tailor import decode
from tailor import lora as L
from tailor.model import CharTokenizer, Config, Model, forward, init_params
from tailor.serve import AdapterPool, generate, generate_merged

CHARS = "\nabcdefghij: "
CFG = Config(vocab=len(CHARS), ctx=32, dim=16, heads=2, layers=2)


@pytest.fixture
def model():
    return Model(CFG, init_params(CFG, 0), CharTokenizer(CHARS))


def _adapter(p, rank, seed):
    lc = L.LoRAConfig(rank=rank, alpha=2.0 * rank)
    ad = L.init_adapter(p, lc, seed)
    rng = np.random.default_rng(seed)
    for k in ad:
        if k.endswith(".B"):
            ad[k] = rng.normal(0, 0.5, ad[k].shape).astype(np.float32)
    return ad, lc


def test_kv_cache_decoding_matches_full_forward(model):
    prompts = [model.tok.encode("abc: "), model.tok.encode("hij: "), model.tok.encode("a: ")]
    got = decode.run(model.params, CFG, prompts, 10, lambda lg, rows: lg.argmax(-1))
    for s, g in zip(prompts, got, strict=False):
        seq = list(s)
        for _ in range(10):
            seq.append(int(forward(model.params, CFG, np.array([seq]))[0][0, -1].argmax()))
        assert seq[len(s) :] == g


def test_pooled_batch_equals_merged_weights_per_adapter(model):
    pool = AdapterPool(model.params)
    pool.add("one", *_adapter(model.params, 2, 1))
    pool.add("two", *_adapter(model.params, 6, 2))  # different ranks get zero-padded
    reqs = [("one", "abc: "), (None, "abc: "), ("two", "abc: "), ("one", "jih: "), ("two", "a: ")]
    a = generate(pool, model, reqs, max_new=8)
    b = generate_merged(pool, model, reqs, max_new=8)
    assert a == b
    assert len({a[0], a[1], a[2]}) > 1  # the adapters really change the output


def test_pooled_memory_is_one_base_plus_small_adapters(model):
    pool = AdapterPool(model.params)
    for i in range(4):
        pool.add(f"a{i}", *_adapter(model.params, 2, i))
    assert pool.pooled_bytes() < 0.5 * pool.merged_bytes()
