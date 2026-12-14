FROM python:3.13-slim
# ffmpeg converts and cuts the audio; DejaVu fonts let PDF exports show Cyrillic and other scripts
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[postgres,whisper]" && useradd -m minutes && mkdir /data && chown minutes /data
USER minutes
# Download the speech model into the image, so a fresh server (Render's free tier restarts often) doesn't fetch it
# again. "base" is a fair trade on a 512 MB machine; "small" is better and needs about 1 GB.
ARG WHISPER_MODEL=base
RUN if [ -n "$WHISPER_MODEL" ]; then \
      python -c "from faster_whisper import WhisperModel; WhisperModel('$WHISPER_MODEL', device='cpu', compute_type='int8')"; \
    fi
ENV DATABASE_URL=sqlite:////data/minutes.db MINUTES_DATA_DIR=/data/notes WHISPER_MODEL=${WHISPER_MODEL} PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "minutes serve --port ${PORT}"]
