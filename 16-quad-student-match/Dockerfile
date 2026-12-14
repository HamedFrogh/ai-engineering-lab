FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[postgres]" && useradd -m quad && mkdir /data && chown quad /data
USER quad
ENV DATABASE_URL=sqlite:////data/quad.db PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "quad serve --port ${PORT}"]
