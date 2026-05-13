"""
FastAPI application entry point — OpenAI Realtime architecture.

Backend role is now thin:
  - Authenticate users (JWT)
  - Mint ephemeral OpenAI Realtime tokens
  - Serve KB tool calls from the realtime model
  - Track per-user concurrency + daily-minute caps
  - Embed the KB into pgvector at startup

Audio NEVER touches this server. The browser holds a WebRTC peer
connection directly with OpenAI; the only data flowing through us is
JSON (token mint, KB search, session-end report).

Middleware order (outer → inner):
  CORS → Request ID → Logging → Error Handler
"""

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.db.postgres import init_db, close_db, get_db_status
from app.logger import get_logger
from app.memory.redis_client import get_redis, close_redis
from app.middleware import (
    ErrorHandlerMiddleware,
    LoggingMiddleware,
    RequestIDMiddleware,
    setup_cors,
)

logger = get_logger(__name__)


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    settings = get_settings()

    # Fail-fast on missing required keys. A silently-empty OPENAI_API_KEY
    # would cause every /token request to 500 — discover that at boot.
    missing = settings.missing_required_keys()
    if missing:
        from app.config import _ENV_PATH
        msg = (
            f"Missing required API keys: {missing}. "
            f"Check {_ENV_PATH} (must be UTF-8 without BOM)."
        )
        logger.error("startup_config_invalid", missing_keys=missing, env_path=str(_ENV_PATH))
        raise RuntimeError(msg)

    application = FastAPI(
        title="Voice Agent API",
        description="Multilingual voice assistant powered by OpenAI Realtime + KB tool calls",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Innermost first → outermost last
    application.add_middleware(ErrorHandlerMiddleware)
    application.add_middleware(LoggingMiddleware)
    application.add_middleware(RequestIDMiddleware)
    setup_cors(application)

    # ── Default JSON error responses for routing failures ────────────────────
    @application.exception_handler(404)
    async def not_found_handler(request, exc):
        request_id = getattr(request.state, "request_id", "unknown")
        return JSONResponse(
            status_code=404,
            content={"error": "Not found", "code": "NOT_FOUND", "request_id": request_id},
        )

    @application.exception_handler(405)
    async def method_not_allowed_handler(request, exc):
        request_id = getattr(request.state, "request_id", "unknown")
        return JSONResponse(
            status_code=405,
            content={"error": "Method not allowed", "code": "METHOD_NOT_ALLOWED", "request_id": request_id},
        )

    # ── Startup ──────────────────────────────────────────────────────────────
    @application.on_event("startup")
    async def on_startup():
        """Initialize database, Redis, and the KB pipeline."""
        try:
            await init_db()
            logger.info("database_ready")
        except Exception as exc:
            logger.error("database_startup_failed", error=str(exc))

        try:
            await get_redis()
            logger.info("redis_ready")
        except Exception as exc:
            logger.error("redis_startup_failed", error=str(exc))

        # KB bootstrap (embed if changed + build BM25 index + warmup model).
        # Non-fatal: realtime endpoints will return a fallback context if KB is down.
        try:
            from app.core.kb_embedder import embed_kb_if_changed, embed_query
            from app.core.kb_retriever import get_retriever
            chunks_written = await embed_kb_if_changed()
            await get_retriever().build_bm25_index()
            await embed_query("warmup")
            logger.info("rag_pipeline_ready", chunks_embedded=chunks_written)
        except Exception as exc:
            logger.error("rag_pipeline_startup_failed", error=str(exc))

        logger.info(
            "application_started",
            environment=settings.environment,
            log_level=settings.log_level,
            cors_origins=settings.cors_origins,
            realtime_model=settings.openai_realtime_model,
        )

    @application.on_event("shutdown")
    async def on_shutdown():
        """Close database and Redis connections gracefully."""
        await close_db()
        await close_redis()
        logger.info("application_shutdown")

    # ── Public endpoints ─────────────────────────────────────────────────────
    @application.get("/")
    async def root():
        return {"name": "Voice Agent API", "version": "1.0.0", "docs": "/docs"}

    @application.get("/health")
    @application.get("/healthz")
    async def health():
        """Health check used by Docker, load balancers, and uptime monitors."""
        db_status = await get_db_status()
        redis_status = {"ok": False}
        try:
            redis = await get_redis()
            await redis.ping()
            redis_status = {"ok": True}
        except Exception as exc:
            redis_status = {"ok": False, "error": str(exc)}

        ok = bool(db_status.get("ok")) and bool(redis_status.get("ok"))
        return JSONResponse(
            status_code=200 if ok else 503,
            content={
                "status": "ok" if ok else "degraded",
                "database": db_status,
                "redis": redis_status,
            },
        )

    @application.get("/metrics")
    async def metrics():
        """
        Prometheus scrape endpoint. In multi-worker (gunicorn) mode, aggregates
        across workers via the multiprocess collector. In single-process dev
        mode, exposes the in-process registry directly.

        Also exposes a Redis-sourced gauge for active realtime sessions, since
        the authoritative count lives in Redis (not in any single worker's RAM).
        """
        from fastapi import Response
        from app.observability import render_metrics

        # Sample Redis at scrape time so we report ground truth (workers
        # don't share state, but Redis does).
        try:
            redis = await get_redis()
            global_raw = await redis.get("rt:slots:global")
            global_active = int(global_raw) if global_raw else 0
        except Exception:
            global_active = -1  # surfaces as a clear "Redis unreachable" signal

        body, ctype = render_metrics()
        # Append a Redis-sourced gauge as plain text. Doing this inline (rather
        # than a custom collector) keeps the async Redis call out of the sync
        # collector machinery and avoids event-loop foot-guns.
        extra = (
            "# HELP voice_agent_realtime_sessions_active "
            "Currently active realtime sessions (read from Redis at scrape time).\n"
            "# TYPE voice_agent_realtime_sessions_active gauge\n"
            f"voice_agent_realtime_sessions_active {global_active}\n"
        ).encode("utf-8")
        return Response(body + extra, media_type=ctype)

    # ── Routers ──────────────────────────────────────────────────────────────
    from app.api.auth import router as auth_router
    from app.api.realtime import router as realtime_router

    application.include_router(auth_router)
    application.include_router(realtime_router)

    return application


# Module-level app instance used by uvicorn / gunicorn workers.
app = create_app()
