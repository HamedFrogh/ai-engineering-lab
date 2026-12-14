# Ember: an LLM inference engine you can read, with benchmarks for every idea in it

What an LLM costs to serve depends less on the model than on the engine around it. vLLM, TGI,
SGLang and TensorRT-LLM all rest on the same handful of ideas: a KV cache, paged KV memory,
continuous batching, prefix caching and speculative decoding. Ember implements each of them in
about 500 lines of NumPy, around a small GPT trained from scratch on Tiny Shakespeare. It proves
each one changes nothing about the output, measures what each one buys, and serves the model over
an OpenAI-style streaming API.

| What | Result |
|---|---|
| KV cache vs recomputing the sequence for every token | **11.5x faster** decoding (614 vs 53 tokens/s) |
| Continuous vs static batching, requests arriving at 80% of capacity | time to first token **−84%**, mean latency **−38%** |
| Batching 16 requests vs serving one at a time, all queued at once | **1.44x** throughput |
| Paged KV (16-token blocks) vs reserving the full context per request | **42% less** KV memory per request |
| Prefix cache, 32 requests sharing a 96-token system prompt | **85% less** prefill work, time to first token **−70%** |
| Speculative decoding, 62k-parameter draft for an 812k-parameter target | **2.4 tokens per target pass**, 1.21x faster greedy, up to 1.48x sampled |
| Exactness | cached logits within 1.1e-5 of a full recompute; greedy output identical in all six modes, preemption included |

All numbers come from [`artifacts/report.md`](artifacts/report.md). `ember bench` rebuilds it in
about 30 seconds, and CI reruns it and fails if any of 11 gates is missed.

```text
$ ember generate $'ROMEO:\n' --max-tokens 100 --seed 3
ROMEO:
All be come nother have the are such speed.

Prither:
Why, cand you with the deservition.

GLOUCESTE

[100 tokens in 0.10s, 1019 tok/s, paged engine]
```

It is a 0.8M-parameter character model trained for 36 minutes on 4 CPU cores, so the
Shakespeare is mostly the shape of Shakespeare. The engine is the point.

## How it works

```
  requests ──► waiting queue ──► scheduler ──────────────────────────────► one flat batch of tokens per step
                  ▲   (FIFO; admit when the        decodes first (1 token each),         │
                  │    prompt's pages fit)         then prefill chunks, up to a          ▼
                  │                                token budget                  embed ─► for each layer:
                  │                                                                │   norms, QKV, MLP: once for the whole batch
     preempted ───┘  (pool full: newest request        KV pool: 256 pages × 16 tokens   │   attention: decodes in one batched gather
     requests         gives back its pages and         per layer, a page table per      │   over their pages, prefill chunks per sequence
                      recomputes later)                request, refcounts, prefix hash ▼
                                                                                 logits ─► sample ─► stream token
```

1. **Model** ([`model.py`](src/ember/model.py)). A GPT decoder: learned positions, pre-norm
   RMSNorm, causal multi-head attention, GELU MLP, tied embeddings. 4 layers, 128 wide, 4 heads,
   128-character context, 65-character vocabulary. The backward pass is written by hand and checked
   against finite differences (relative error under 3e-8 for every parameter). Trained with AdamW
   on 90% of Tiny Shakespeare: validation loss 1.70. The draft model for speculative decoding is one
   layer, 64 wide: 1.78, trained in 11 minutes.
2. **Paged KV cache** ([`engine.py`](src/ember/engine.py)). Keys and values live in one pool of
   fixed 16-token pages, like vLLM's PagedAttention. Each request holds a page table and takes a new
   page only when it fills the last one, so it uses memory for the tokens it has, not for the
   longest it could get. On this workload a request ends at 66 tokens on average (74 once rounded up
   to whole pages), and paging cuts KV memory per request by 42% against reserving all 128.
3. **Continuous batching with chunked prefill.** Every step, the scheduler takes one token from each
   decoding request and fills the rest of a token budget with chunks of new prompts. A finished
   request leaves at once and a waiting one takes its place at the next step. Requests are admitted
   only when their whole prompt has pages; if the pool runs dry mid-decode, the newest request is
   **preempted**: it gives back its pages and recomputes later. A static policy (admit a batch, run
   it to the end) is kept for comparison.
4. **One batch, two kinds of attention.** Norms, projections and the MLP run once over every token
   in the step. Decoding rows attend in one batched gather over their own pages, the NumPy stand-in
   for a paged-attention kernel. Prefill chunks attend one request at a time.
5. **Prefix cache.** Each full page is keyed by a hash of every token up to its end, chained page
   by page. A new prompt walks the chain and reuses whatever is cached, with refcounts so several
   requests can share a page, and least-recently-used eviction of cached pages nobody holds. The
   prompt's last token is always recomputed, because its logits are needed.
6. **Speculative decoding** ([`speculative.py`](src/ember/speculative.py)). The draft guesses k
   tokens; the target scores all of them in one pass. A guess x is kept with probability
   min(1, p(x)/q(x)); at the first rejection the next token is drawn from max(0, p − q),
   renormalised; if all are kept, one bonus token comes from p (Leviathan et al. 2023, Chen et al.
   2023). The output has exactly the target's distribution, and in greedy mode it is the target's
   greedy output. Both KV caches roll back after each round.
7. **Service** ([`service.py`](src/ember/service.py)). FastAPI with `POST /v1/completions` in the
   OpenAI shape, token streaming over server-sent events, and Prometheus `/metrics`. One background
   thread owns the engine; requests from any number of clients join the running batch.

## Proving it changes nothing

An inference optimisation that changes the output is a bug. The tests and the benchmark check:

- KV-cached logits against a full forward pass, with prefill split into chunks and mixed with other
  requests: largest gap **1.1e-5**.
- Greedy output against the no-cache baseline in six modes (continuous, static, no prefix cache,
  8-token prefill chunks, a pool so small it preempts every request, and speculative decoding with
  k = 4): **identical** for all 10 requests.
- Sampled output does not depend on batching or preemption: each request carries its own random
  generator and uses one draw per token.
- Speculative sampling keeps the target's distribution: a chi-square test over 4,000 seeds.
- Pages: every page returns to the pool when requests finish; refcounts and eviction are unit-tested.

## What each idea buys, honestly

- **KV cache: 11.5x.** Without it every new token reruns the whole sequence.
- **Batching: 1.44x** over one request at a time, with 48 requests queued together. With everything
  queued up front, continuous and static batching finish at about the same rate (0.97x here):
  continuous needs 128 steps instead of 194, but each step does more work. On a CPU this small model
  is partly compute-bound; on a GPU decoding is memory-bound, and batching is closer to free.
- **Continuous batching under live traffic.** Its real win is when requests keep arriving. With
  Poisson arrivals at 80% of capacity, a static batch makes a new request wait for the whole
  running batch to finish. Continuous batching cuts mean time to first token from 137 ms to 22 ms.
  This run uses a simulated clock, fitted on the machine (1.4 ms per step plus 0.19 ms per token),
  so the comparison does not wobble with CPU noise; the engine still does the real work.
- **Prefix cache: 85% less prefill** for chat-style traffic where every request starts with the
  same system prompt, once one request has warmed the cache.
- **Speculative decoding: up to 1.5x.** The draft agrees with the target 49% to 73% of the time,
  and each target pass yields 2.4 to 4.1 tokens. The wall-clock gain is smaller than that because
  the draft is not free: with k = 6 guesses it costs about as much as it saves (0.98x greedy), and
  k = 2 to 4 is the sweet spot (1.2x greedy, 1.4x to 1.5x sampled). These steps take about a
  millisecond, so CPU noise matters; each timing is the best of three runs. The tokens-per-pass
  figure is deterministic and is what CI gates strictly; the wall-clock gate only requires that
  speculative decoding is not slower.

## Run it

```bash
cd 07-ember-inference
pip install -e ".[dev]"

ember generate "JULIET:" --max-tokens 120            # streams from the paged engine
ember generate "JULIET:" --temperature 0 --speculative 4
ember bench --write          # all benchmarks, rewrites artifacts/report.md (about 30 s)
ember check                  # gates on the committed report
ember serve                  # http://127.0.0.1:8000/docs
pytest
python scripts/train_models.py   # retrain both models from scratch (about 45 minutes on 4 cores)
```

```bash
curl -sN localhost:8000/v1/completions -H 'content-type: application/json' \
  -d '{"prompt": "JULIET:\n", "max_tokens": 40, "stream": true}'
# data: {"id": "cmpl-…", "object": "text_completion", "choices": [{"index": 0, "text": "P", "finish_reason": null}]}
# …
# data: [DONE]
```

## Limits

- **NumPy on a CPU.** Absolute speeds are tiny; the ratios and the exactness are the point. On a
  GPU the bottleneck is memory bandwidth rather than Python and BLAS calls, so each gain has a
  different size there.
- **A toy model.** 0.8M parameters, characters as tokens, 128-token context. The engine code does
  not depend on the size, but nothing here was run at real scale.
- Speculative decoding runs one request at a time, outside the batched engine; the server does not
  use it.
- Preemption recomputes rather than swapping pages to CPU memory. No quantisation, no tensor
  parallelism, no custom kernels.
- The prefix cache shares only full 16-token pages, and only after they have been computed:
  requests in the same burst that arrive before the first one finishes its prompt don't share.
- The live-traffic comparison uses a simulated clock with a fitted step-cost model, as described
  above.
- Tiny Shakespeare is public-domain text; see [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md).

## Stack

Python 3.11+, NumPy (model, training, engine), FastAPI and uvicorn (streaming API), pytest, ruff,
GitHub Actions.
