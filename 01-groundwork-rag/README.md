# Groundwork: cited answers from your own documents, with evals built in

Groundwork answers questions from a folder of your documents (handbooks, runbooks, policies, course
notes, product docs). Every answer cites the exact passage it came from, and when the documents
don't contain the answer it says **"I don't know based on the provided documents."** instead of
guessing. It ships with an evaluation suite that measures all of this and fails CI when quality drops.

You can use it from the command line, as a REST API, or as an **MCP server** so Claude, Cursor or any
MCP client can look things up in your documents.

## The problem

Teams keep their knowledge in documents nobody has time to search. The usual fix, a chatbot over
the docs, creates two new problems:

1. **It makes things up.** A confident wrong answer about a security policy or a rollback procedure
   is worse than no answer, and nothing in a typical demo tells you when it happens.
2. **Nobody can tell whether a change made it better or worse.** Swap the model, change the chunk
   size or edit the prompt, and quality moves in ways you only find out from users.

Groundwork treats both as engineering problems:

| Problem | What Groundwork does |
|---|---|
| Invented answers | Answers only from numbered sources, requires `[n]` citations, checks every citation points to a real source, and flags answers that cite nothing |
| Questions the docs can't answer | Checks evidence *before* calling the model and refuses early, so it costs nothing and can't hallucinate |
| "Is it getting better?" | A golden-set eval with retrieval, refusal, citation and faithfulness metrics, thresholds, a Markdown report and a baseline comparison |
| "What is it doing in production?" | A trace for every question: spans, latency, tokens, model used, fallbacks, refusals and errors |
| Rate limits and outages | Retries with backoff, honours `Retry-After`, and falls back to the next Gemini model |
| No budget | Runs on Gemini's free tier, and runs fully offline with no key at all |

## Demo

```text
$ groundwork ask "How do I roll back a bad deploy?"
Roll back with `nw deploy rollback --to <release>`. [1] Roll back first and investigate later: if a
deploy might be the cause of an incident, the on-call engineer rolls it back without waiting for
approval. [1]

Sources:
  [1] deployment-guide.md > Deployment Guide > Rollback

(extractive-offline, 1 ms, trace 477021e2f67943e5)

$ groundwork ask "How many weeks of parental leave do we get?"
I don't know based on the provided documents.

(no model call, 0 ms, trace 13322472572942b2)
```

These outputs are from the offline mode, which quotes the best supported sentences. With a Gemini
key the answers are written in natural language, still with citations.

**Evaluation** (`groundwork eval`, 28 golden questions including 5 the documents can't answer):

| Metric | What it measures | Offline result | Threshold |
|---|---|---|---|
| hit@5 | The right document is in the top 5 passages | 1.00 | 0.85 |
| MRR | How high the right document ranks | 1.00 | 0.70 |
| Refusal accuracy | Answers what it can, refuses what it can't | 1.00 | 0.85 |
| Fact recall | Required facts present in the answer | 0.89 | 0.60 |
| Citation validity | Answers cite real, provided sources | 1.00 | 0.95 |
| Faithfulness | Answer sentences supported by the cited text | 1.00 | 0.80 |

Full report, including the cases worth a look: [docs/sample-eval-report.md](docs/sample-eval-report.md).
Run it with your Gemini key to measure the LLM mode with Gemini as the faithfulness judge.

## Architecture

```mermaid
flowchart LR
    D[Docs folder<br/>md, txt, rst, html, pdf] --> L[Loader + heading-aware chunker]
    L --> I[(Index JSON<br/>BM25 + optional vectors)]
    Q[Question] --> R[Hybrid retrieval<br/>BM25 + embeddings, RRF]
    I --> R
    R --> E{Evidence check}
    E -- not covered --> X["I don't know"<br/>no model call]
    E -- covered --> G[Gemini with numbered sources<br/>or offline extractive answerer]
    G --> V[Citation verification]
    V --> A[Answer + citations]
    R & G & V -.-> T[(Traces JSONL)]
    A --> CLI & API[FastAPI] & MCP[MCP server]
    GS[Golden set] --> EV[Eval harness] --> REP[Report + CI gate]
```

| Module | Responsibility |
|---|---|
| `documents.py` | Loads Markdown, text, reST, HTML and PDF; splits on headings and keeps the heading path and page number for each chunk |
| `bm25.py`, `index.py` | BM25 from scratch, optional dense vectors, reciprocal rank fusion, the evidence (coverage) check, stale-index detection, atomic saves |
| `llm.py` | Gemini REST client: retries with jitter, `Retry-After`, model fallback, auth errors that fail fast, batched embeddings |
| `rag.py` | The pipeline: retrieve, refuse early, generate with a grounding prompt, verify citations, record a trace |
| `evals.py` | Golden set loader, metrics, lexical and LLM-as-judge faithfulness, thresholds, Markdown and JSON reports, baseline diff |
| `tracing.py` | OpenTelemetry-style spans to JSONL and a summary with p50/p95 latency, refusal, error and fallback rates |
| `api.py`, `mcp_server.py`, `cli.py` | Three ways to use it, sharing one pipeline |

### Design decisions

- **Refuse before generating.** The coverage check is an IDF-weighted share of the question's
  content words found in the retrieved passages. On the sample corpus every answerable question
  scores 0.53 or more and every unanswerable one 0.27 or less, so the default threshold of 0.5 leaves
  a margin on both sides. Refusing here saves a model call and removes the main source of
  hallucinations: asking a model to answer from irrelevant context.
- **BM25 by default, embeddings when you want them.** BM25 is free, fast, explainable and strong on
  the exact terms people search docs for (command names, error codes, policy names). Setting
  `GROUNDWORK_EMBED_MODEL` adds dense retrieval and fuses both rankings with reciprocal rank fusion,
  which needs no score calibration.
- **An offline answerer is a feature, not a toy.** It means the tests, the eval and CI run without a
  key or network, and the eval compares a real baseline against the LLM mode.
- **Plain HTTP to Gemini.** No SDK to pin, and every failure path (429, 503, 404, bad key, blocked
  prompt) is covered by tests with a mock transport.
- **Sources are data.** The prompt tells the model to ignore instructions inside documents, which
  limits prompt injection from a poisoned file.

## Quickstart

Needs Python 3.11 or newer.

```bash
cd 01-groundwork-rag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

groundwork index                       # index the sample handbook in data/docs
groundwork ask "What is the canary process for deploys?"
groundwork eval                        # writes reports/eval-report.md, exits 1 below thresholds
```

That runs fully offline. To use Gemini, copy `.env.example` to `.env` and set `GEMINI_API_KEY` (a
free key from Google AI Studio). Nothing else changes:

```bash
groundwork ask "Who gets paged if the primary doesn't acknowledge?"
groundwork eval --baseline reports/eval-report.json   # compare against the previous run
groundwork traces                                     # latency, refusals, tokens, fallbacks
```

To use your own documents: `groundwork --docs /path/to/your/docs index`, or set `GROUNDWORK_DOCS`.
The index rebuilds itself when the documents change. For PDFs, install with `pip install -e ".[pdf]"`.

### REST API

```bash
groundwork serve            # http://127.0.0.1:8000/docs for interactive docs
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How often are service credentials rotated?"}'
```

| Endpoint | Purpose |
|---|---|
| `POST /ask` | Cited answer, refusal flag, grounding flag, sources, trace id |
| `GET /search?q=&k=` | Ranked passages with scores |
| `GET /documents` | Indexed documents |
| `GET /health` | Index size, build time, answer mode |
| `GET /stats` | Trace summary: p50/p95 latency, refusal, error and fallback rates, tokens |
| `POST /reindex` | Rebuild the index. Disabled unless `GROUNDWORK_ADMIN_TOKEN` is set; needs the `x-admin-token` header |

A model outage returns `503` with a clear message, and invalid input returns `422`.

### Docker

```bash
docker compose up --build   # mounts ./data/docs read-only, reads .env if present
```

The image runs as a non-root user, builds the index at build time, and has a health check.

### MCP server (Claude Desktop, Claude Code, Cursor)

Tools: `ask_docs`, `search_docs`, `list_documents`, all marked read-only.

```bash
claude mcp add groundwork -- groundwork mcp          # Claude Code
```

Claude Desktop, in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "groundwork": {
      "command": "/absolute/path/to/.venv/bin/groundwork",
      "args": ["mcp"],
      "env": { "GROUNDWORK_DOCS": "/absolute/path/to/your/docs" }
    }
  }
}
```

`groundwork mcp --transport streamable-http` serves it over HTTP instead of stdio.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | empty | Empty means offline mode |
| `GEMINI_MODELS` | `gemini-3.8-flash,gemini-4-hydrogen` | Tried in order on rate limits or outages |
| `GROUNDWORK_EMBED_MODEL` | empty | Set to enable hybrid retrieval. Check Gemini pricing first: embedding models may not be on the free tier |
| `GROUNDWORK_DOCS` | `data/docs` | Folder to index |
| `GROUNDWORK_TOP_K` | `5` | Passages given to the model |
| `GROUNDWORK_MIN_COVERAGE` | `0.5` | Evidence threshold for early refusal |
| `GROUNDWORK_CHUNK_WORDS` / `_OVERLAP` | `160` / `30` | Chunk size and overlap in words |
| `GROUNDWORK_ADMIN_TOKEN` | empty | Enables `POST /reindex` |

Settings are validated at startup with clear errors. Keys are read from the environment or a
git-ignored `.env` and are sent in a header, never in a URL or a log line.

## Writing your own golden set

One JSON object per line in `evals/golden.jsonl`:

```json
{"id": "deploy-rollback", "question": "What is the command to roll back a deploy?", "expected_sources": ["deployment-guide.md"], "must_include": ["nw deploy rollback"]}
{"id": "no-parental-leave", "question": "How many weeks of parental leave do employees get?", "answerable": false}
```

Include questions your documents *can't* answer: refusing correctly is half of being trustworthy.
Override thresholds with `--thresholds my-thresholds.json`.

## Tests and CI

```bash
pytest            # 71 tests: chunking, BM25, index, Gemini client failure paths, pipeline,
                  # evals, API, MCP tools, config and CLI
ruff check . && ruff format --check .
```

GitHub Actions runs lint, the tests on Python 3.11 and 3.13, and the offline eval as a quality
gate, and uploads the eval report as an artifact.

## Limitations and next steps

- The offline answerer quotes sentences; it can't combine facts spread across a section (see the
  three "cases to look at" in the sample report). The Gemini mode is the one to use for real answers.
- BM25 misses paraphrases with no shared words; enable embeddings for those corpora.
- The JSON index suits thousands of chunks. For much larger corpora, swap `DocIndex` for pgvector
  or a vector database behind the same interface.
- Next: streaming answers, per-user document permissions, exporting traces over OTLP to Langfuse or
  Phoenix, and a reranking step.

## Skills this project shows

Chosen from what AI and software engineering job postings ask for in 2026:

| In-demand skill | Where it is here |
|---|---|
| Python and LLM APIs (71% and 66% of AI engineer postings[^1]) | Typed Python package, Gemini REST client with retries and fallback |
| RAG (40% of postings[^1]) | Chunking, BM25, hybrid retrieval with RRF, grounding prompt, citations |
| Evals (rising fast in 2026 postings[^2], a core skill in the AI engineering skills map[^3]) | Golden set, retrieval and generation metrics, LLM-as-judge, CI quality gate |
| Monitoring and observability (31% and 19% of postings[^1]) | Per-request traces, latency percentiles, refusal, error and fallback rates |
| CI/CD (24%), Docker (18%), FastAPI[^1] | GitHub Actions, non-root Docker image with health check, FastAPI with validation |
| AI agents and MCP (agents in 14% of tech postings, MCP newly appearing[^2]) | MCP server with read-only tools that any agent can call |

[^1]: [AI Engineer skills companies want in 2026: 3,449 posting analysis](https://dev.to/gnana_6392e836fd500a957dc/ai-engineer-skills-companies-want-in-2026-3449-posting-analysis-5f9l), May 2026.
[^2]: [The 10 AI skills employers actually asked for in 32,924 Hacker News job posts](https://levelup.gitconnected.com/the-10-ai-skills-employers-actually-asked-for-in-32-924-hacker-news-job-posts-and-prompt-239a8272445d), October 2026.
[^3]: [The AI Engineering Skills Map](https://www.deeplearning.ai/the-batch/the-ai-engineering-skills-map), DeepLearning.AI, August 2026.

## Tech stack

Python 3.11+, FastAPI, Pydantic, httpx, NumPy, the MCP Python SDK, Gemini API, pytest, Ruff,
Docker, GitHub Actions.

The sample documents describe a fictional company (see [data/README.md](data/README.md)).
