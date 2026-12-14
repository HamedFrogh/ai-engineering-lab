# Tailor: fine-tune, align and serve a language model with LoRA, int8 and DPO

Most companies don't train models; they adapt one. The everyday tools for that are LoRA (train a
tiny add-on instead of the whole model), quantized bases (QLoRA), preference tuning (DPO, the
cheaper successor to RLHF) and serving many adapters from one copy of the base (as S-LoRA, Punica
and vLLM's multi-LoRA do). Tailor builds every one of these by hand in NumPy, gradients included,
on a 0.8M-parameter GPT pretrained on Tiny Shakespeare, measures each against the obvious
alternative, and serves three task adapters plus an aligned "cheerful" adapter behind one
OpenAI-style endpoint.

| What | Result |
|---|---|
| LoRA rank 8 on three new tasks (uppercase, reverse, drop vowels) | **0% → 100%** exact match on 200 held-out words each, training **8%** of the parameters |
| LoRA vs full fine-tuning on `reverse` | same 100%, with **12x less** optimizer memory (0.52 vs 6.51 MB) and a 262 kB file instead of a 3.25 MB model |
| int8 frozen base (QLoRA-style) | base is **28%** of its fp32 size, language-model loss unchanged (1.664 vs 1.663), adapter still at **99.5%** |
| Rank sweep on `reverse` | rank 1: 46%, rank 2: 88%, rank 8: 100%, rank 32: 99.5% |
| DPO toward warm, upbeat text (β = 0.5, the shipped adapter) | reward **0.08 → 0.31**, while 96% of the base's real-word rate and its Shakespeare loss (+0.02) are kept |
| DPO pushed harder (β = 0.1) | reward 0.85, but real-word rate falls from 0.71 to 0.55: reward hacking, measured |
| One pooled pass for mixed adapters vs a merged model per adapter | identical outputs on 64 mixed requests, **26%** of the memory, 0.86x the speed |

All numbers come from [`artifacts/report.md`](artifacts/report.md), written by `tailor experiments`
(about 12 minutes on 4 CPU cores). CI retrains an adapter, re-runs the adapters and the serving
equivalence check, and fails if any of 10 gates is missed.

```text
$ tailor generate $'reverse: gentle\n'                    # the base model knows no tasks
The stand to the sta
$ tailor generate --adapter reverse $'reverse: gentle\n'  # 262 kB adapter on top
eltneg
$ tailor generate --sample --seed 4 $'KING:\n'
Why ploishood, from to bears dies friends.
$ tailor generate --adapter cheerful --sample --seed 4 $'KING:\n'
Why quick-thees youngs, joyn'd suffulf,
To me from I my have wore betuies?
```

It is a tiny character model, so the Shakespeare is mostly its shape. The point is the training
and serving machinery, which is the same at 7B parameters.

## How it works

```
          frozen base (fp32 or int8, per-column scales)
                         │
   LoRA:  W x  +  (α/r) · A (B x)        A: d×r, B: r×d, B starts at 0, so step 0 = base model
                         │
  ┌──────────────┬───────┴────────┬─────────────────────┐
  SFT            DPO              merge                 pooled serving
  loss on the    -log σ(β[(π_c - ref_c)                 one batch, mixed adapters:
  answer only    - (π_r - ref_r)])  W + (α/r)AB         base x + per-row A_i (B_i x),
                 pairs ranked by    (1.3 ms)            grouped by adapter slot
                 a reward model                                │
                                                        FastAPI micro-batcher (5 ms window)
                                                        /v1/completions  model = base | upper | …
```

- **Training from scratch, by hand.** `model.py` is a GPT with a hand-written backward pass. LoRA
  never forms a d×d gradient it doesn't need: `lora.py` turns the full weight gradient G into
  `dA = s·G·Bᵀ` and `dB = s·Aᵀ·G`. A finite-difference test checks both.
- **SFT** (`train.py`): prompts like `reverse: castle\n`, loss on the answer tokens only, Adam with
  gradient clipping and a cosine schedule. Train and test words never overlap.
- **QLoRA-style** (`lora.quantize`): the base is stored as int8 with one scale per output column and
  dequantized on the fly; only the adapter trains.
- **DPO** (`dpo.py`): the base samples 6 continuations for each of 822 prompts, a reward (warm
  words minus dark words) picks the best and worst, and 649 pairs train the adapter against the
  frozen base as the reference. Best-of-6 sampling is the baseline: no training, 6x the compute
  at serving time.
- **Serving** (`serve.py`, `service.py`): every adapter's A and B are stacked into one tensor, with
  the scale folded in and lower ranks zero-padded. Each request row carries an adapter slot (0 =
  plain base), and the low-rank update runs once per slot on just its rows. Decoding uses a KV
  cache. Requests that land within 5 ms are batched together whatever adapter they ask for.

## Proving it does what it says

- Finite-difference checks of the LoRA gradients and of the DPO loss gradient.
- A fresh adapter (B = 0) gives exactly the base model's logits.
- KV-cached decoding produces the same greedy tokens as recomputing the whole sequence.
- Pooled serving produces the same text as a merged model per adapter on 64 mixed requests (100%).
- CI starts the server and sends `upper`, `reverse` and `drop` requests at the same moment; they
  come back as `CASTLE`, `eltsac` and `cstl` from a single batch.

## What the numbers say, honestly

- **LoRA's appeal is cost, not quality.** Full fine-tuning also reaches 100%; LoRA gets there with
  8% of the trainable parameters, an eighth of the optimizer memory and a file you can swap per
  request.
- **Adapters forget, and that's fine here.** On Shakespeare, a task adapter's loss climbs from 1.66
  to about 6.5 (full fine-tuning: 8.0), because 900 steps of one task overwrite the model's habits.
  Lower rank forgets less (rank 1: 5.1). The base itself is untouched, so plain requests keep the
  original model; that is the practical case for adapters over fine-tuned copies.
- **rsLoRA (α/√r) didn't help at rank 32** in this setup (92.5% vs 99.5% with α = 2r). Reported as
  measured, not as the paper's claim.
- **DPO is a dial, not a switch.** β = 0.1 nearly triples the reward of β = 0.5, but by writing
  fewer real words: the reward model counts warm words, not good sentences. The shipped adapter
  is the gentle one, and two gates hold its fluency and Shakespeare loss near the base's.
- **Pooled serving trades a little speed for a lot of memory.** In NumPy on a CPU, the
  per-slot loop is 14% slower than running merged copies; on a GPU, Punica-style kernels
  remove most of that gap. The memory saving (26%) grows with every adapter added.

## Run it

```bash
pip install -e ".[dev]"
tailor info                                  # the base and the shipped adapters
tailor generate --adapter upper $'upper: lantern\n'
tailor train --quick                         # train a small adapter in about 10 s
tailor experiments --workers 4               # every result above (~12 min), writes artifacts/
tailor check --rerun                         # gates, re-running adapters and serving checks
tailor serve --port 8000                     # then:
curl -s localhost:8000/v1/completions -H 'content-type: application/json' \
  -d '{"model": "reverse", "prompt": "reverse: castle\n"}'
```

`/v1/models` lists the adapters, `/metrics` reports requests, batches, tokens and batch size in
Prometheus format. Everything runs offline; there are no API keys.

## Limits

- A 0.8M-parameter character model on toy tasks. The algorithms are the real ones; the absolute
  numbers (timings, ranks needed) are not what you'd see on a 7B model.
- The reward model is a word list, not a learned model from human preferences, which is exactly
  why it can be hacked; the gates watch for that, they don't prevent it.
- Each configuration is trained once (one seed), so small differences, like rank 32 with and
  without rsLoRA, may be noise.
- int8 is weight-only with per-column scales; no 4-bit NF4 or double quantization as in QLoRA.
- Serving is single-process NumPy on CPU: no GPU kernels, streaming or paged KV memory (those are
  in [07 Ember](../07-ember-inference/)).

## Stack

Python 3.11+, NumPy (model, backprop, LoRA, DPO, int8), FastAPI and Uvicorn, pytest, Ruff,
GitHub Actions. Tiny Shakespeare from Andrej Karpathy's char-rnn ([attribution](data/ATTRIBUTION.md)).
