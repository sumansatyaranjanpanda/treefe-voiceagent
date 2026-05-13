# ─────────────────────────────────────────────────────────────────────────────
# Backend image — production OpenAI Realtime voice agent
# Two stages so the runtime image doesn't ship build-essential / pip cache.
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: builder ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# build-essential is needed to compile some wheels (asyncpg, hiredis, etc.)
# on platforms that don't have prebuilt wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies into a virtualenv we'll copy to the runtime stage.
COPY pyproject.toml ./
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Two pip install passes:
#   1. CPU-only torch from PyTorch's index (~200MB vs the default ~2GB CUDA
#      wheel). The backend has no GPU so the CUDA build is dead weight.
#   2. Everything else from PyPI. Splitting also means a network blip on
#      torch doesn't force a re-download of the smaller wheels on retry.
# --retries 8 + --timeout 300 survives flaky home/CI networks that trigger
# IncompleteRead on multi-hundred-MB wheels.
RUN pip install --upgrade pip && \
    pip install \
        --retries 8 --timeout 300 \
        --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        torch && \
    pip install \
        --retries 8 --timeout 300 \
        --no-cache-dir \
        . uvloop httptools


# ── Stage 2: runtime ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/home/appuser/.cache/huggingface

# Minimal runtime dependencies. tini is used as PID 1 for clean signal handling
# (Ctrl+C / docker stop sends SIGTERM that tini forwards correctly).
RUN apt-get update && apt-get install -y --no-install-recommends \
    tini curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root user. Pre-create the cache directories the app + sentence-transformers
# write to, with appuser ownership. Critical: when a named volume mounts onto
# one of these paths, it inherits the directory's ownership at first mount —
# so if we created /home/appuser as root and let the volume mount on top,
# the volume would be root-owned and appuser couldn't write to it (silent
# RAG bootstrap failures, exactly the bug we just hit).
RUN useradd -m -u 1000 -s /bin/bash appuser \
    && mkdir -p /home/appuser/.cache/huggingface \
                /app/logs \
                /tmp/prometheus_multiproc \
    && chown -R appuser:appuser /home/appuser /app/logs /tmp/prometheus_multiproc
WORKDIR /app

# Copy the prebuilt venv from builder
COPY --from=builder /opt/venv /opt/venv

# App code (owned by appuser)
COPY --chown=appuser:appuser . /app/

# Prometheus multiprocess directory + KB path (overrideable via env)
ENV PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus_multiproc \
    KB_FILE_PATH=/app/identityy_knowledge_base.md

USER appuser

EXPOSE 8000

# Health check the orchestrator + load balancer can rely on. /health returns
# 503 if Redis or Postgres are unreachable; we exit non-zero so the platform
# treats that as unhealthy and routes traffic elsewhere.
# start-period generous because first boot downloads the bge-m3 embedding
# model (~1.2GB) and builds the BM25 index. After the model is cached in
# the hf_cache volume, subsequent boots are fast and 90s is overkill — but
# extra slack here is cheap; a tight start-period turns "still booting"
# into "marked unhealthy and replaced," which is the worst kind of flap.
HEALTHCHECK --interval=15s --timeout=5s --start-period=600s --retries=5 \
    CMD curl -fsS http://localhost:8000/health || exit 1

# tini forwards signals cleanly to gunicorn → uvicorn workers.
ENTRYPOINT ["/usr/bin/tini", "--"]

# Gunicorn config controls workers, timeouts, and graceful shutdown.
# See gunicorn_conf.py — driven by GUNICORN_WORKERS env (default = 2*CPU+1).
CMD ["gunicorn", "app.main:app", "-c", "gunicorn_conf.py"]
