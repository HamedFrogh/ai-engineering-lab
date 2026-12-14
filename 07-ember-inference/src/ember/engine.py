"""A small serving engine: paged KV cache, continuous batching, chunked prefill, prefix caching, preemption.

Every scheduled sequence contributes some tokens to one flat batch. The dense parts of each layer (norms,
QKV and MLP matmuls) run once over the whole batch; attention runs per sequence against that sequence's
pages in a shared KV pool. That is the same split vLLM makes, just in NumPy.
"""

from __future__ import annotations

import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .model import Model, attend
from .sampling import SamplingParams, sample


class OutOfBlocks(Exception):
    pass


class BlockManager:
    """Hands out fixed-size KV pages. Full pages can be kept after their sequence ends, keyed by a hash of
    every token up to the page's end, so a later prompt with the same prefix can reuse them."""

    def __init__(self, num_blocks: int, prefix_cache: bool = True):
        self.num_blocks = num_blocks
        self.prefix_cache = prefix_cache
        self.free: deque[int] = deque(range(num_blocks))
        self.ref = [0] * num_blocks
        self.evictable: OrderedDict[int, None] = OrderedDict()  # ref 0 but still holds a cached prefix
        self.by_hash: dict[int, int] = {}
        self.hash_of: dict[int, int] = {}

    @property
    def num_free(self) -> int:
        return len(self.free) + len(self.evictable)

    @property
    def num_used(self) -> int:
        return self.num_blocks - self.num_free

    def allocate(self) -> int:
        if self.free:
            b = self.free.popleft()
        elif self.evictable:
            b, _ = self.evictable.popitem(last=False)  # least recently used cached page
            del self.by_hash[self.hash_of.pop(b)]
        else:
            raise OutOfBlocks
        self.ref[b] = 1
        return b

    def release(self, b: int) -> None:
        self.ref[b] -= 1
        assert self.ref[b] >= 0
        if self.ref[b] == 0:
            if b in self.hash_of:
                self.evictable[b] = None
            else:
                self.free.append(b)

    def lookup(self, h: int) -> int | None:
        b = self.by_hash.get(h) if self.prefix_cache else None
        if b is not None:
            if self.ref[b] == 0:
                del self.evictable[b]
            self.ref[b] += 1
        return b

    def register(self, b: int, h: int) -> None:
        if self.prefix_cache and h not in self.by_hash and b not in self.hash_of:
            self.by_hash[h] = b
            self.hash_of[b] = h


@dataclass(eq=False)
class Sequence:
    sid: int
    tokens: list[int]
    prompt_len: int
    params: SamplingParams
    arrival: float
    on_token: Callable[[Sequence, int], None] | None = None
    blocks: list[int] = field(default_factory=list)
    hashes: list[int] = field(default_factory=list)
    num_computed: int = 0
    finish_reason: str | None = None
    first_token_time: float | None = None
    finish_time: float | None = None
    prefix_hit_tokens: int = 0
    logits: list[np.ndarray] = field(default_factory=list)  # filled only when the engine records them

    def __post_init__(self):
        self.rng = np.random.default_rng(self.params.seed)

    @property
    def output(self) -> list[int]:
        return self.tokens[self.prompt_len :]

    @property
    def pending(self) -> int:
        return len(self.tokens) - self.num_computed


@dataclass
class EngineStats:
    steps: int = 0
    prefill_tokens: int = 0  # prompt tokens whose KV we computed
    prefix_hit_tokens: int = 0  # prompt tokens whose KV came from the prefix cache
    decode_tokens: int = 0
    preemptions: int = 0
    peak_blocks: int = 0
    batch_tokens: list[int] = field(default_factory=list)


class Engine:
    def __init__(
        self,
        model: Model,
        num_blocks: int = 256,
        block_size: int = 16,
        max_seqs: int = 16,
        max_batched_tokens: int = 512,
        prefix_cache: bool = True,
        policy: str = "continuous",
        clock: Callable[[], float] = time.perf_counter,
        record_logits: bool = False,
    ):
        assert policy in ("continuous", "static")
        cfg = model.cfg
        self.model, self.bs, self.max_seqs, self.budget, self.policy, self.clock = (
            model,
            block_size,
            max_seqs,
            max_batched_tokens,
            policy,
            clock,
        )
        shape = (cfg.layers, num_blocks * block_size, cfg.heads, cfg.head_dim)
        self.k = np.zeros(shape, np.float32)
        self.v = np.zeros(shape, np.float32)
        self.blocks = BlockManager(num_blocks, prefix_cache)
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.stats = EngineStats()
        self.record_logits = record_logits
        self._next_id = 0

    @property
    def kv_bytes_per_block(self) -> int:
        return 2 * self.k[:, : self.bs].nbytes

    def add_request(self, prompt, params: SamplingParams | None = None, on_token=None) -> Sequence:
        params = params or SamplingParams()
        ids = self.model.tok.encode(prompt) if isinstance(prompt, str) else list(prompt)
        ctx = self.model.cfg.ctx
        if not 0 < len(ids) < ctx:
            raise ValueError(f"prompt must be 1 to {ctx - 1} tokens, got {len(ids)}")
        if params.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        seq = Sequence(self._next_id, ids, len(ids), params, self.clock(), on_token)
        self._next_id += 1
        self.waiting.append(seq)
        return seq

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def run(self) -> None:
        while self.has_work():
            self.step()

    # scheduling

    def _match_prefix(self, seq: Sequence) -> None:
        """Point the sequence at cached pages for the longest cached run of full prompt blocks. The last
        prompt token is always recomputed, because we need its logits."""
        h = 0
        for j in range((len(seq.tokens) - 1) // self.bs):
            h = hash((h, *seq.tokens[j * self.bs : (j + 1) * self.bs]))
            b = self.blocks.lookup(h)
            if b is None:
                break
            seq.blocks.append(b)
            seq.hashes.append(h)
        seq.num_computed = len(seq.blocks) * self.bs

    def _admit(self) -> None:
        if self.policy == "static" and self.running:
            return
        while self.waiting and len(self.running) < self.max_seqs:
            seq = self.waiting[0]
            self._match_prefix(seq)
            if not self._grow(seq, len(seq.tokens)):  # pages for the whole prompt, reserved up front
                self._free(seq)
                seq.num_computed = 0
                break
            self.waiting.popleft()
            if seq.prompt_len == len(seq.tokens):  # a fresh request, not a resumed one
                seq.prefix_hit_tokens = seq.num_computed
                self.stats.prefix_hit_tokens += seq.num_computed
            self.running.append(seq)

    def _free(self, seq: Sequence) -> None:
        for b in reversed(seq.blocks):
            self.blocks.release(b)
        seq.blocks, seq.hashes = [], []

    def _preempt(self, seq: Sequence) -> None:
        """Drop the sequence's pages and put it back at the front of the queue; it will recompute later."""
        self.running.remove(seq)
        self._free(seq)
        seq.num_computed = 0
        self.waiting.appendleft(seq)
        self.stats.preemptions += 1

    def _grow(self, seq: Sequence, upto: int) -> bool:
        while len(seq.blocks) * self.bs < upto:
            try:
                seq.blocks.append(self.blocks.allocate())
            except OutOfBlocks:
                return False
        return True

    def _schedule(self) -> list[tuple[Sequence, int]]:
        self._admit()
        batch, budget = [], self.budget
        # decodes first (one token each), then prefill chunks, oldest first
        for seq in sorted(self.running, key=lambda s: (s.pending > 1, s.arrival, s.sid)):
            if budget == 0:
                break
            n = min(seq.pending, budget)
            batch.append((seq, n))
            budget -= n
        # make sure every scheduled sequence has pages; if not, preempt the newest running sequence
        i = 0
        while i < len(batch):
            seq, n = batch[i]
            if self._grow(seq, seq.num_computed + n):
                i += 1
                continue
            victim = max(self.running, key=lambda s: (s.arrival, s.sid))
            self._preempt(victim)
            batch = [(s, m) for s, m in batch if s is not victim]
            if victim is seq:
                continue
            i = 0  # pages freed: retry from the start
        return batch

    # the forward pass

    def step(self) -> list[Sequence]:
        batch = self._schedule()
        if not batch:
            if self.waiting and not self.running:
                raise RuntimeError("a single request does not fit in the KV pool")
            return []
        m, bs = self.model, self.bs
        toks = np.concatenate([seq.tokens[seq.num_computed : seq.num_computed + n] for seq, n in batch])
        pos = np.concatenate([np.arange(seq.num_computed, seq.num_computed + n) for seq, n in batch])
        tables = [np.asarray(seq.blocks) for seq, _ in batch]
        slots = np.concatenate(
            [
                t[p // bs] * bs + p % bs
                for t, (seq, n) in zip(tables, batch, strict=True)
                for p in [np.arange(seq.num_computed, seq.num_computed + n)]
            ]
        )
        # Rows with a single new token (decodes) attend in one padded, batched gather over their pages, the
        # NumPy stand-in for a paged-attention kernel. Prefill chunks attend one sequence at a time.
        starts = np.cumsum([0] + [n for _, n in batch[:-1]])
        single = [j for j, (_, n) in enumerate(batch) if n == 1]
        multi = [j for j, (_, n) in enumerate(batch) if n > 1]
        if single:
            rows = starts[single]
            lens = np.array([batch[j][0].num_computed + 1 for j in single])
            kp = np.arange(lens.max())
            mask = kp[None, :] < lens[:, None]
            gather = np.stack(
                [
                    tables[j][np.minimum(kp, lens[r] - 1) // bs] * bs + np.minimum(kp, lens[r] - 1) % bs
                    for r, j in enumerate(single)
                ]
            )
        scale = 1 / np.sqrt(m.cfg.head_dim)
        x = m.embed(toks, pos)
        for i in range(m.cfg.layers):
            q, k, v = m.layer_qkv(i, x)
            self.k[i, slots], self.v[i, slots] = k, v
            out = np.empty_like(q)
            if single:
                kg, vg = self.k[i][gather], self.v[i][gather]  # (batch, length, heads, head_dim)
                sc = np.einsum("bhd,blhd->bhl", q[rows], kg) * scale
                sc = np.where(mask[:, None, :], sc, -1e9)
                sc = np.exp(sc - sc.max(-1, keepdims=True))
                out[rows] = np.einsum("bhl,blhd->bhd", sc / sc.sum(-1, keepdims=True), vg)
            for j in multi:
                seq, n = batch[j]
                off, upto = starts[j], seq.num_computed + n
                kp_j = np.arange(upto)
                ks = tables[j][kp_j // bs] * bs + kp_j % bs
                out[off : off + n] = attend(q[off : off + n], self.k[i, ks], self.v[i, ks], pos[off : off + n], kp_j)
            x = m.layer_out(i, x, out)

        ends = np.cumsum([n for _, n in batch]) - 1
        sampling = [j for j, (seq, n) in enumerate(batch) if n == seq.pending]
        logits = m.head(x[ends[sampling]]) if sampling else None
        now = self.clock()
        st = self.stats
        st.steps += 1
        st.batch_tokens.append(len(toks))
        finished = []
        for j, (seq, n) in enumerate(batch):
            was_prefill = seq.num_computed < seq.prompt_len
            if was_prefill:
                st.prefill_tokens += min(n, seq.prompt_len - seq.num_computed)
            seq.num_computed += n
            self._register_full_blocks(seq)
            if j not in sampling:
                continue
            row = logits[sampling.index(j)]
            if self.record_logits:
                seq.logits.append(row)
            tok = sample(row, seq.params, seq.rng)
            seq.tokens.append(tok)
            st.decode_tokens += 1
            if seq.first_token_time is None:
                seq.first_token_time = now
            if seq.on_token:
                seq.on_token(seq, tok)
            if len(seq.output) >= seq.params.max_tokens or len(seq.tokens) >= m.cfg.ctx:
                seq.finish_reason = "length" if len(seq.output) >= seq.params.max_tokens else "context"
                seq.finish_time = now
                self.running.remove(seq)
                self._free(seq)
                finished.append(seq)
        st.peak_blocks = max(st.peak_blocks, self.blocks.num_used)
        return finished

    def _register_full_blocks(self, seq: Sequence) -> None:
        bs = self.bs
        while len(seq.hashes) < seq.num_computed // bs:
            j = len(seq.hashes)
            h = hash((seq.hashes[-1] if seq.hashes else 0, *seq.tokens[j * bs : (j + 1) * bs]))
            seq.hashes.append(h)
            self.blocks.register(seq.blocks[j], h)


def generate_naive(model: Model, prompt_ids: list[int], sp: SamplingParams) -> list[int]:
    """The baseline with no KV cache: every new token reruns the whole sequence."""
    from .model import forward

    ids, rng = list(prompt_ids), np.random.default_rng(sp.seed)
    while len(ids) - len(prompt_ids) < sp.max_tokens and len(ids) < model.cfg.ctx:
        logits, _, _ = forward(model.params, model.cfg, np.asarray(ids)[None])
        ids.append(sample(logits[0, -1], sp, rng))
    return ids[len(prompt_ids) :]
