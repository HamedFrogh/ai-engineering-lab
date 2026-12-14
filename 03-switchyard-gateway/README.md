# Switchyard: an LLM gateway that keeps answering when a provider goes down

Switchyard sits between your apps and your LLM providers. Apps talk to it with the OpenAI API they
already use, and ask for a **route** ("fast", "smart" or "auto") instead of a vendor model. Switchyard
picks the model, retries and falls back when a provider fails, answers repeats from a cache, keeps each
team inside its rate limits and monthly budget, strips personal data before a prompt leaves, and records
every request as metrics and a usage log.

A reproducible load test replays 600 requests through the real pipeline while the primary provider has
a one-minute outage and both providers throw random 429s. It gates CI: availability, spend, routing
accuracy, latency, and zero wrong cache hits, PII leaks or budget overruns.

## The problem

Every company that ships LLM features ends up building the same layer between apps and providers. It is
an "AI platform" or "LLMOps" job, and it is where most production incidents and surprise bills come from:

| Problem | What Switchyard does |
|---|---|
| A provider has an outage or rate-limits you, and your feature goes down | Each route is a fallback chain. Retries with exponential backoff and jitter (honouring `Retry-After`), a per-model **circuit breaker** that stops sending traffic to a failing model and probes it later, and a deadline per request |
| Every request goes to the most expensive model | **Cost-aware routing**: `auto` scores each prompt (length, code, reasoning words, multi-part questions) and sends simple ones to a small model. The score and its reasons come back in a header |
| The same questions are paid for again and again | **Two-layer cache**: exact, plus a conservative "normalized" match for paraphrases that differ only in case, punctuation, contractions, filler words or plurals. Scoped per tenant and per route, deterministic requests only |
| One team's script burns the whole quota or budget | Per-tenant **token-bucket rate limits** (requests and tokens per minute) and **monthly budgets**. Worst-case cost is reserved before the call and settled after, so concurrent requests can't jointly overspend |
| Customer emails, card numbers and API keys end up in a vendor's logs | **Redaction** of emails, phone numbers, Luhn-valid card numbers, IBANs, IP addresses and common API key formats before anything is cached, logged or sent |
| Apps hard-code one vendor's SDK and model names | **OpenAI-compatible API** (`/v1/chat/completions`, streaming, `/v1/models`), so any OpenAI SDK works by changing the base URL. Providers: Gemini, any OpenAI-compatible server (OpenAI, vLLM, Ollama, LM Studio), and a simulated one |
| "Which team spent what, and why was it slow?" | Prometheus `/metrics` (requests, tokens, cost, cost saved, upstream attempts, circuit state, latency histograms), `/v1/usage` per key, `/healthz`, and a JSONL ledger of every request |

## Demo

```text
$ switchyard chat "What's the capital of France? Mail me at jane@example.com" --repeat 2
[1] route fast (simple: short, direct)
    model alpha-small · cache miss · cost $0.000032 · 454 ms · attempts alpha-small:ok
    redacted before sending: {'EMAIL': 1}
    [alpha-small] Simulated answer to: What's the capital of France? Mail me at [EMAIL]
[2] route fast (simple: short, direct)
    model alpha-small · cache exact · cost $0.000000 · 0 ms · attempts none
    redacted before sending: {'EMAIL': 1}

$ switchyard chat "Analyze the trade-offs of Kafka vs SQS"
[1] route smart (complex: asks for reasoning: analyze, trade-offs)
    model alpha-large · cache miss · cost $0.003160 · 3720 ms · attempts alpha-large:ok
```

Over HTTP, with the official OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-demo-acme")
reply = client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "What is YAML?"}])
```

Every response says what happened:

```text
x-switchyard-route: fast
x-switchyard-model: alpha-small
x-switchyard-cache: miss
x-switchyard-cost-usd: 0.00004260
x-switchyard-attempts: 1
x-switchyard-complexity: simple;score=0
x-switchyard-redacted: EMAIL=1
```

## Results

`switchyard bench`: 600 requests from three tenants on simulated time. The primary provider is down for
60 of the 300 seconds and returns 429s on 4% of calls (2% for the backup). 45% of questions are one-offs;
the rest repeat with paraphrases and deliberate near-misses ("capital of France" vs "capital of Spain",
"5 km" vs "50 km", "Python faster than Java" vs the reverse). One tenant has a tiny budget and one a low
rate limit, so those policies fire too.

| Check | Result | Gate |
|---|---|---|
| Availability (requests that passed policy and got an answer) | 100% | ≥ 99.5% |
| Spend saved vs. "strongest model, no cache" | 80.5% | ≥ 50% |
| Routing accuracy vs. hand labels | 96.0% | ≥ 85% |
| p95 latency | 3.80 s | ≤ 4 s |
| Wrong cache hits (answer to a different question) | 0 | 0 |
| Cache hits across tenants | 0 | 0 |
| Planted PII reaching a provider | 0 | 0 |
| Tenants over budget | 0 | 0 |

**Ablation**, same traffic with features switched off:

| Configuration | Served | Availability | p95 latency | Cache hits | Cost per 1k served |
|---|---|---|---|---|---|
| Full | 566 | 100.0% | 3.80 s | 35.7% | $0.546 |
| No cache | 560 | 100.0% | 3.82 s | 0% | $0.760 |
| No routing (always the strong model) | 512 | 100.0% | 4.55 s | 35.4% | $1.745 |
| No fallback | 475 | 83.2% | 3.46 s | 39.4% | $0.451 |
| None (one model, no cache) | 395 | 78.1% | 3.88 s | 0% | $2.580 |

What it shows: fallback is what keeps the service up during the outage (83% without it); routing is
the biggest cost lever (3.2x cheaper per request than always using the strong model, which also runs
tenants out of budget sooner); the cache cuts another 28% of spend on this traffic. Full report:
[docs/sample-benchmark-report.md](docs/sample-benchmark-report.md).

These numbers come from simulated providers with illustrative prices and latencies (small models about
25x cheaper than large ones, which matches typical price lists). They show that the mechanisms work and
how they trade off. They are not a measurement of any vendor.

## Design

```text
client (any OpenAI SDK)
   │  POST /v1/chat/completions  {"model": "auto", ...}   Authorization: Bearer <tenant key>
   ▼
┌──────────────────────────────── Switchyard ────────────────────────────────┐
│ 1 authenticate   key → tenant (keys stored as SHA-256, compared in constant time)
│ 2 policy         route allowed for this tenant? input under the size limit?
│ 3 redact         emails, phones, cards, IBANs, IPs, API keys → [EMAIL], [CARD], ...
│ 4 rate limit     token buckets: requests/min and tokens/min        → 429 + Retry-After
│ 5 route          "auto" → complexity score → "fast" or "smart"
│ 6 cache          exact, then normalized; tenant- and route-scoped  → hit costs $0
│ 7 budget         reserve worst case for the route                  → 402 if it won't fit
│ 8 upstream       chain: model A (retry, backoff) → model B ...  circuit breaker per model
│ 9 settle         bill real tokens, store in cache, metrics, JSONL ledger
└─────────────────────────────────────────────────────────────────────────────┘
   ▼
Gemini · OpenAI-compatible (vLLM, Ollama, OpenAI) · simulated
```

| Module | Role |
|---|---|
| `config.py` | TOML config: providers, models with prices, routes, tenants. Validated at startup |
| `providers.py` | Gemini REST, OpenAI-compatible, and a deterministic simulated provider with fault injection. All failures become one of `rate_limited`, `server`, `timeout`, `auth`, `not_found`, `bad_request` |
| `router.py` | Complexity classifier; retry/backoff/fallback loop with deadline |
| `breaker.py` | Closed → open → half-open (one probe at a time) → closed |
| `cache.py` | Exact and normalized layers, TTL, LRU |
| `limits.py` | Token buckets; budget reservations |
| `redact.py` | PII and secret patterns |
| `gateway.py` | The pipeline above; usage summaries; health |
| `api.py` | FastAPI app: OpenAI-shaped responses and errors, SSE streaming |
| `bench.py`, `workload.py` | Load test, labelled traffic, thresholds, ablation |

### Decisions and trade-offs

- **Routes, not model names.** Clients never name a vendor model, so changing provider or price tier
  is a config change, not a deploy of every app.
- **What triggers a retry, a fallback or neither.** 429, 5xx and timeouts are retried on the same model
  with backoff. Auth and not-found errors skip straight to the next model (retrying won't fix a bad key).
  A 400 stops immediately: a malformed request fails the same way everywhere, and falling back would just
  multiply the cost.
- **429s don't trip the breaker.** A rate-limited provider is healthy but busy; only 5xx, timeouts and
  auth failures count towards opening the circuit.
- **A heuristic router, measured.** A learned router could do better, but this one is free, instant and
  explains itself, and the benchmark gives any replacement a number to beat. Its known misses are in the
  test traffic on purpose (for example, "Explain in depth how garbage collection works in the JVM" has
  none of the surface signals it looks for).
- **A conservative cache instead of embedding similarity.** Embedding caches catch more paraphrases but
  can serve the answer for "capital of Spain" to "capital of France". Switchyard's normalized layer only
  matches questions whose content words, numbers, negations and word order are identical, earlier turns
  must match exactly, and the cache is keyed by tenant and route so one customer never sees another's
  answer. Only `temperature = 0` requests are cached. The benchmark audits every hit.
- **Reserve, then settle.** Checking "spent < budget" before a call lets ten concurrent requests all pass
  and overshoot together. Reserving the worst case (max tokens on the dearest model in the route, plus a
  20% margin for estimate error) makes the budget a hard limit.
- **Streaming is buffered.** The gateway needs the whole answer to cache and bill it, so it streams the
  finished answer to the client in chunks. Clients that expect streaming work unchanged, but the first
  token arrives when the last one does.
- **Virtual time for testing.** Nothing calls `time.time()` directly. The benchmark runs on a simulated
  clock, so five minutes of traffic, outage included, replays in about a second and gives the same numbers every time.

## Run it

```bash
cd 03-switchyard-gateway
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                                   # 115 tests
switchyard bench --out reports           # load test + ablation, exits 1 if a threshold is missed
switchyard chat "What is JSON?" --repeat 2
switchyard serve                         # http://127.0.0.1:8000, demo keys: sk-demo-acme, sk-demo-globex, sk-demo-initech
```

With no config it runs the built-in offline config: two simulated providers, three demo tenants, no keys
needed. Or with Docker:

```bash
docker build -t switchyard . && docker run -p 8000:8000 switchyard
curl -s localhost:8000/v1/chat/completions -H "Authorization: Bearer sk-demo-acme" \
  -H "content-type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"What is JSON?"}]}'
```

### With real models

[configs/gemini.example.toml](configs/gemini.example.toml) routes to Gemini with a local Ollama model as
the fallback:

```bash
export GEMINI_API_KEY=...              # free key from Google AI Studio
export SWITCHYARD_API_KEY=pick-a-long-random-key
SWITCHYARD_CONFIG=configs/gemini.example.toml switchyard serve
```

Set the prices in that file to your provider's current price list (the ones there are placeholders).
To add a tenant, run `switchyard hash-key <their key>` and put the hash in `key_sha256`, so the config
never holds a key in plain text.

### API

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat completions, `stream: true` supported. `model` is a route |
| `GET /v1/models` | The routes this key may use |
| `GET /v1/usage` | This key's requests, cache hits, tokens, spend and budget left this month |
| `GET /healthz` | `ok`, `degraded` (some model is being avoided), `partial` or `down`, with circuit states |
| `GET /metrics` | Prometheus text format |

Errors use the OpenAI error shape: 400 invalid request, 401 bad key, 402 over budget, 403 route not
allowed, 429 rate limited (with `Retry-After`), 502 every upstream failed, 504 deadline exceeded.

## Limits and next steps

- Gemini and OpenAI-compatible providers are tested against recorded HTTP responses, not live APIs.
- State (rate limits, budgets, cache, breakers) lives in one process. Running several replicas needs a
  shared store such as Redis; the components are small and isolated so they can be swapped.
- Token counts before a call are estimates (about 4 characters per token); billing uses the provider's
  reported counts.
- Redaction is pattern-based: it catches structured identifiers, not names or addresses in free text.
  A bare run of digits is not treated as a phone number, to avoid mangling order numbers.
- Next: true streaming pass-through, an embedding-based cache layer behind the same audit, a learned
  router trained on the benchmark labels, and OpenTelemetry traces.
