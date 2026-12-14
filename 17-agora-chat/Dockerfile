FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[postgres]" && useradd -m agora && mkdir /data && chown agora /data
USER agora
ENV DATABASE_URL=sqlite:////data/agora.db PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "agora serve --port ${PORT}"]
