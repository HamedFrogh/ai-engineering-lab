# AI Engineering Lab

Production-minded AI and software engineering projects, one per folder. Each project solves a
practical problem, runs locally for free (Gemini free tier or fully offline), and comes with tests,
CI and a README covering the problem, architecture, results and trade-offs.

## Projects

| # | Project | What it does | Stack |
|---|---|---|---|
| 01 | [Groundwork](01-groundwork-rag/) | Cited Q&A over your own documents that says "I don't know" instead of guessing, with an eval suite that gates CI, request tracing, a REST API and an MCP server | Python, RAG (BM25 + embeddings), Gemini, evals, FastAPI, MCP, Docker, GitHub Actions |
| 02 | [Oncall Agent](02-oncall-agent/) | An incident-triage agent that investigates alerts with tools, asks a human before changing production, blocks prompt-injected and ungrounded actions, pauses and resumes runs, and gates CI on trajectory evals and a red-team suite | Python, agents, Gemini function calling, guardrails, human-in-the-loop, evals, FastAPI, GitHub Actions |
| 03 | [Switchyard](03-switchyard-gateway/) | An OpenAI-compatible LLM gateway that routes simple prompts to cheap models, falls back and trips circuit breakers when a provider fails, caches repeats without serving wrong answers, enforces per-team rate limits and budgets, and redacts PII, with a load test under a simulated outage that gates CI | Python, LLMOps, routing, resilience (retries, circuit breakers), caching, rate limiting, Prometheus, FastAPI, Docker, GitHub Actions |
| 04 | [Trackside](04-trackside-tinyml/) | A railway vibration classifier trained from scratch in NumPy, quantized to int8 and exported as dependency-free C that fits in 1.8 KB of flash and 960 bytes of RAM on a Cortex-M0+, with CI proving the C is bit-exact with the Python model and cross-compiling for Arm | Python, NumPy, TinyML, int8 quantization, fixed-point arithmetic, C99, Arm Cortex-M, embedded CI, GitHub Actions |
| 05 | [Apprentice](05-apprentice-distill/) | Distills an LLM intent classifier into a 2 MB model that answers 74% of real banking messages itself and sends only the unsure ones to the LLM, within 0.2 points of the LLM's accuracy at a quarter of the cost, with active learning, calibrated confidence, a drift alarm with overnight retraining, and gates in CI | Python, LLM distillation, active learning, calibration, model cascades, scikit-learn, Gemini structured output, FastAPI, MLOps, GitHub Actions |
| 06 | [Marquee](06-marquee-recsys/) | A two-stage recommender: ALS, co-watch and popularity retrieval, a learned ranker that adds recency (+13% nDCG offline), a from-scratch IVF-PQ vector index (99.8% recall scanning 2% of 100k items), cold-start fold-in, and a simulated A/B test with CUPED and an A/A check, all gated in CI | Python, recommender systems, implicit ALS, learning to rank, vector search (IVF-PQ), A/B testing, CUPED, NumPy, SciPy, scikit-learn, FastAPI, GitHub Actions |
| 07 | [Ember](07-ember-inference/) | An LLM inference engine in NumPy around a GPT trained from scratch: paged KV cache, continuous batching with chunked prefill and preemption, prefix caching, speculative decoding and an OpenAI-style streaming API, each proven not to change the output and benchmarked (11.5x from the KV cache, time to first token -84% under live traffic, 85% less prefill with a shared prompt), with gates in CI | Python, LLM inference and serving, KV cache, PagedAttention, continuous batching, speculative decoding, transformers from scratch, NumPy, FastAPI, SSE streaming, GitHub Actions |
| 08 | [Tailor](08-tailor-lora-dpo/) | Fine-tunes, aligns and serves a small GPT with everything written by hand in NumPy: LoRA adapters that take three new tasks from 0% to 100% while training 8% of the weights, an int8 base (QLoRA-style) at 28% of the memory, DPO preference tuning with reward hacking measured, and one server that runs mixed adapters in a single batch, all gated in CI | Python, LLM fine-tuning, LoRA, QLoRA, DPO, RLHF, quantization, multi-adapter serving, NumPy, FastAPI, GitHub Actions |
| 09 | [Sentinel](09-sentinel-graph-fraud/) | Catches payment-fraud rings whose members look like normal accounts by learning from how accounts connect: shared devices, chains of transfers, sign-up bursts. A relational GraphSAGE written from scratch in NumPy plus neighbour-averaged features lift PR-AUC from 0.62 to 0.81 and catch 52% of camouflaged ring members at 1% false positives (10% without the graph), with a temporal split, late labels, an inductive scoring API and gates in CI | Python, graph neural networks, GraphSAGE, fraud detection, SIGN, gradient boosting, imbalanced classification, NumPy, SciPy, scikit-learn, FastAPI, GitHub Actions |
| 10 | [Tempo](10-tempo-forecasting/) | Forecasts 28 days of daily sales for 300 store-product series with one global gradient-boosted quantile model (30% lower error than last week's sales), calibrates its ranges with conformal prediction so a 95% range really covers 95%, and turns forecasts into order quantities with the newsvendor rule, all checked by a rolling-origin backtest that gates CI | Python, time-series forecasting, probabilistic forecasting, quantile regression, conformal prediction, inventory optimization, scikit-learn, NumPy, FastAPI, GitHub Actions |

## Conventions

- Every project is self-contained: its own dependencies, tests, CI workflow and README.
- No API keys in the repository. Keys come from environment variables or a git-ignored `.env`.
- Each project can run without paid services.

## Author

Hamed Frogh · [GitHub](https://github.com/HamedFrogh) · [Portfolio](https://hamedfrogh.github.io)
