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

## Conventions

- Every project is self-contained: its own dependencies, tests, CI workflow and README.
- No API keys in the repository. Keys come from environment variables or a git-ignored `.env`.
- Each project can run without paid services.

## Author

Hamed Frogh · [GitHub](https://github.com/HamedFrogh) · [Portfolio](https://hamedfrogh.github.io)
