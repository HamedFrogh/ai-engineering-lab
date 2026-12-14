FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd -m zapis && mkdir /data && chown zapis /data
USER zapis
ENV ZAPIS_DB=/data/zapis.db PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "zapis serve --port ${PORT}"]
