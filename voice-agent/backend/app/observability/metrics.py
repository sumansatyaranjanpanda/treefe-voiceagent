"""
Prometheus metrics — domain-specific instrumentation for the realtime API.

Conventions:
  - All metrics use the `voice_agent_` namespace.
  - Counters end in `_total`; histograms in `_seconds` or `_minutes`.
  - Labels are kept low-cardinality. We never label by user_id (unbounded).

Multiprocess (gunicorn workers):
  When PROMETHEUS_MULTIPROC_DIR is set, prometheus-client writes counter
  and histogram updates to that directory; the /metrics endpoint aggregates
  them via MultiProcessCollector. See gunicorn_conf.py for the env wiring
  and worker hooks (child_exit must mark dead workers so their files are
  cleaned up — otherwise gauges drift).
"""

import os

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
    multiprocess,
)

# Standard latency buckets for sub-second to multi-second operations.
# Tuned for what voice agents actually look like (median ~500ms, tail to ~5s).
_LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
# Session duration buckets — minutes, since users are gated to ~10 min/day cap.
_DURATION_MIN_BUCKETS = (0.25, 0.5, 1, 2, 5, 10, 20, 30, 60)


# ── Counters ────────────────────────────────────────────────────────────────

realtime_token_mints_total = Counter(
    "voice_agent_realtime_token_mints_total",
    "Total realtime token mint attempts.",
    ("status",),  # success | rejected | openai_error | internal_error
)

cap_hits_total = Counter(
    "voice_agent_cap_hits_total",
    "Times a user was rejected at slot acquisition due to a cap.",
    ("reason",),  # daily_cap | user_limit | global_limit | redis_error
)

kb_searches_total = Counter(
    "voice_agent_kb_searches_total",
    "Total KB searches performed by the realtime model.",
    ("result",),  # success | fallback (KB was unreachable)
)

openai_errors_total = Counter(
    "voice_agent_openai_errors_total",
    "OpenAI API errors during realtime token mint.",
    ("kind",),  # http_4xx | http_5xx | timeout | connect_error | missing_secret
)

sessions_ended_total = Counter(
    "voice_agent_sessions_ended_total",
    "Voice sessions cleanly ended via /session-end.",
)


# ── Histograms ──────────────────────────────────────────────────────────────

realtime_token_mint_duration_seconds = Histogram(
    "voice_agent_realtime_token_mint_duration_seconds",
    "End-to-end latency of /api/realtime/token (auth + caps + OpenAI mint).",
    buckets=_LATENCY_BUCKETS,
)

kb_search_duration_seconds = Histogram(
    "voice_agent_kb_search_duration_seconds",
    "KB retrieval latency seen by the realtime tool bridge.",
    buckets=_LATENCY_BUCKETS,
)

session_duration_minutes = Histogram(
    "voice_agent_session_duration_minutes",
    "Voice session length when reported via /session-end.",
    buckets=_DURATION_MIN_BUCKETS,
)


# ── /metrics rendering ──────────────────────────────────────────────────────

def render_metrics() -> tuple[bytes, str]:
    """
    Render all Prometheus metrics. Aggregates across gunicorn workers when
    PROMETHEUS_MULTIPROC_DIR is set; otherwise renders the in-process registry.

    Returns (body, content_type) ready to ship as the HTTP response.

    Why a fresh CollectorRegistry per call: under multiprocess mode the
    aggregation is done by reading files on disk written by every worker,
    so each scrape needs to re-read the current state. Re-using a registry
    would either show stale data or duplicate metrics.
    """
    if "PROMETHEUS_MULTIPROC_DIR" in os.environ:
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        body = generate_latest(registry)
    else:
        # Single-process (dev): just expose the default global registry.
        body = generate_latest()
    return body, CONTENT_TYPE_LATEST
