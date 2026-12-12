# syntax=docker/dockerfile:1
FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first so code changes don't invalidate this layer.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[pdf]"

COPY data ./data
COPY evals ./evals

# Run as an unprivileged user; the index and traces live in a writable volume.
RUN useradd --create-home --uid 10001 groundwork && mkdir -p /app/.groundwork && chown groundwork /app/.groundwork
USER groundwork

ENV GROUNDWORK_DOCS=/app/data/docs \
    GROUNDWORK_INDEX=/app/.groundwork/index.json \
    GROUNDWORK_TRACES=/app/.groundwork/traces.jsonl

# Build the index at image build time for the bundled docs; it rebuilds itself if mounted docs differ.
RUN groundwork index

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["groundwork", "serve", "--host", "0.0.0.0", "--port", "8000"]
