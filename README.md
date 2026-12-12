# AI Engineering Lab

Production-minded AI and software engineering projects, one per folder. Each project solves a
practical problem, runs locally for free (Gemini free tier or fully offline), and comes with tests,
CI and a README covering the problem, architecture, results and trade-offs.

## Projects

| # | Project | What it does | Stack |
|---|---|---|---|
| 01 | [Groundwork](01-groundwork-rag/) | Cited Q&A over your own documents that says "I don't know" instead of guessing, with an eval suite that gates CI, request tracing, a REST API and an MCP server | Python, RAG (BM25 + embeddings), Gemini, evals, FastAPI, MCP, Docker, GitHub Actions |

## Conventions

- Every project is self-contained: its own dependencies, tests, CI workflow and README.
- No API keys in the repository. Keys come from environment variables or a git-ignored `.env`.
- Each project can run without paid services.

## Author

Hamed Frogh · [GitHub](https://github.com/HamedFrogh) · [Portfolio](https://hamedfrogh.github.io)
