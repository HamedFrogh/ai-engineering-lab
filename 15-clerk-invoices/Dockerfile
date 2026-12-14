FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd -m clerk
USER clerk
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "clerk serve --port ${PORT}"]
