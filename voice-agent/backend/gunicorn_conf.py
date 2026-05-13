"""
Gunicorn config for the Voice Agent backend.

Runs uvicorn workers under gunicorn so we get:
  - Pre-fork worker model (multi-CPU; bypasses Python GIL across processes)
  - Graceful worker restarts on SIGHUP / max_requests
  - Clean shutdown (drains in-flight requests for graceful_timeout seconds)
  - Per-worker uvicorn loops (ASGI-native)

Multiprocess Prometheus metrics:
  prometheus-client uses files in PROMETHEUS_MULTIPROC_DIR to coordinate
  counter/histogram updates across workers. We set the env var here and
  wire `child_exit` to clean up dead workers' files — without this, gauges
  drift after worker recycling because dead workers' counters stay summed.

Tuned for a server with 2-8 CPUs. Override via environment variables.
"""

import multiprocessing
import os
import shutil
from pathlib import Path

# ── Bind & workers ──────────────────────────────────────────────────────────
bind = os.environ.get("GUNICORN_BIND", "0.0.0.0:8000")

# Default: 2 * CPU + 1 (Gunicorn's recommended starting point for IO-bound
# async workloads). Override with GUNICORN_WORKERS for fine-tuning.
_default_workers = max(2, multiprocessing.cpu_count() * 2 + 1)
workers = int(os.environ.get("GUNICORN_WORKERS", _default_workers))
worker_class = "uvicorn.workers.UvicornWorker"

# ── Timeouts ────────────────────────────────────────────────────────────────
# OpenAI session creation can take a couple seconds on cold start. Generous
# request timeout, but graceful_timeout lets us drain cleanly on deploy.
timeout = int(os.environ.get("GUNICORN_TIMEOUT", "30"))
graceful_timeout = int(os.environ.get("GUNICORN_GRACEFUL_TIMEOUT", "20"))
keepalive = int(os.environ.get("GUNICORN_KEEPALIVE", "5"))

# ── Worker recycling ────────────────────────────────────────────────────────
# Recycle each worker after N requests (with jitter) to defend against
# slow memory leaks in deps. 1000 is conservative; adjust if you see
# memory creep in production.
max_requests = int(os.environ.get("GUNICORN_MAX_REQUESTS", "1000"))
max_requests_jitter = int(os.environ.get("GUNICORN_MAX_REQUESTS_JITTER", "100"))

# ── Logging ─────────────────────────────────────────────────────────────────
# Forward gunicorn's own stdlib logger to stdout. Our app's structlog
# handler writes structured logs to logs/backend.log (see app/logger.py).
accesslog = "-"
errorlog = "-"
loglevel = os.environ.get("GUNICORN_LOG_LEVEL", "info")

# ── Misc ────────────────────────────────────────────────────────────────────
# Preload the app in the master process so workers fork after the heavy
# startup (KB embedding model load, BM25 index build) — saves RAM and
# startup time. Trade-off: SIGHUP reloads need a full restart, not graceful.
preload_app = os.environ.get("GUNICORN_PRELOAD", "true").lower() == "true"


# ── Prometheus multiprocess setup ───────────────────────────────────────────
# prometheus-client coordinates across workers via files in this directory.
# Default to /tmp; override via PROMETHEUS_MULTIPROC_DIR for prod. Cleared
# on master start so stale data from a previous run doesn't pollute new
# scrapes — restart = clean slate.
_PROM_DIR = Path(os.environ.get("PROMETHEUS_MULTIPROC_DIR", "/tmp/prometheus_multiproc"))


def on_starting(server):  # gunicorn hook
    """Master start: clear any stale multiproc files from a previous run."""
    if _PROM_DIR.exists():
        shutil.rmtree(_PROM_DIR, ignore_errors=True)
    _PROM_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["PROMETHEUS_MULTIPROC_DIR"] = str(_PROM_DIR)


def child_exit(server, worker):  # gunicorn hook
    """
    Worker died: tell prometheus-client to forget its counter files.
    Without this, dead workers' historical values keep being summed into
    /metrics, inflating counters and corrupting gauges.
    """
    try:
        from prometheus_client import multiprocess
        multiprocess.mark_process_dead(worker.pid)
    except Exception:
        # Don't crash the master on a metric-cleanup hiccup.
        pass
