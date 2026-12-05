# syntax=docker/dockerfile:1
# Multi-arch (linux/arm64 + linux/amd64): every base image and wheel used here
# is published for aarch64, so this builds natively on the OCI A1 (ARM) VM.

FROM ghcr.io/astral-sh/uv:0.11 AS uv

FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    TZ=Asia/Kolkata

COPY --from=uv /uv /usr/local/bin/uv

WORKDIR /app

# Dependencies first (cached layer), pinned by uv.lock
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Then the project itself
COPY market_data ./market_data
RUN uv sync --frozen --no-dev

# Non-root user; data lives on a named volume mounted at /app/data
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/data \
    && chown -R app:app /app/data
USER app

ENV DATA_DIR=/app/data
VOLUME ["/app/data"]

HEALTHCHECK --interval=60s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"HEALTH_PORT\",\"8080\")}/health', timeout=4)" || exit 1

CMD ["market-data", "schedule"]
