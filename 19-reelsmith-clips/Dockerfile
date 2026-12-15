FROM python:3.13-slim
# ffmpeg cuts and renders the clips (libass burns the captions in), DejaVu fonts cover Latin and Cyrillic captions,
# espeak-ng speaks the demo video once at build time
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core espeak-ng \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[postgres,whisper]" && useradd -m reelsmith && mkdir /data /app/sample \
    && chown reelsmith /data /app/sample
USER reelsmith
# The speech model goes into the image so a fresh server (Render's free plan restarts often) doesn't fetch it again.
# "base" is a fair trade on a 512 MB machine; "tiny" is faster on a very small CPU; "small" is better and needs ~1 GB.
ARG WHISPER_MODEL=base
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('$WHISPER_MODEL', device='cpu', compute_type='int8')"
# The free sample video on the site: built here, its words taken from real speech recognition
RUN WHISPER_MODEL=$WHISPER_MODEL reelsmith make-sample /app/sample --whisper
ENV DATABASE_URL=sqlite:////data/reelsmith.db REELSMITH_DATA_DIR=/data/files REELSMITH_SAMPLE_DIR=/app/sample \
    REELSMITH_TRANSCRIBER=whisper WHISPER_MODEL=${WHISPER_MODEL} PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "reelsmith serve --port ${PORT}"]
