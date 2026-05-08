"""
FastAPI application entry point.

Creates the app instance and registers middleware in the correct order:
  Error Handler → Logging → Request ID → CORS

Middleware execution order (request flows top → bottom, response bottom → top):
  1. CORS (outermost — handles preflight)
  2. Request ID (assigns UUID, binds to structlog)
  3. Logging (logs method, path, status, latency)
  4. Error Handler (innermost — catches exceptions → JSON)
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
    """
    Build and configure the FastAPI application.

    Returns:
        Configured FastAPI app with all middleware registered.
    """
    settings = get_settings()

    # Fail-fast: refuse to boot if required API keys are missing.
    # Why: a silently-empty key results in 403 spam on every request, only
    # discovered when a user tries to talk. Better to crash loudly at start.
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
        description="Real-time multilingual voice agent powered by Sarvam AI, OpenRouter, and Groq",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # --- Register middleware (order matters: last added = outermost) ---
    # Innermost first → outermost last
    application.add_middleware(ErrorHandlerMiddleware)
    application.add_middleware(LoggingMiddleware)
    application.add_middleware(RequestIDMiddleware)
    setup_cors(application)  # CORS is outermost

    # --- Default 404 handler returning structured JSON ---
    @application.exception_handler(404)
    async def not_found_handler(request, exc):
        """Return structured JSON for 404 Not Found."""
        request_id = getattr(request.state, "request_id", "unknown")
        return JSONResponse(
            status_code=404,
            content={
                "error": "Not found",
                "code": "NOT_FOUND",
                "request_id": request_id,
            },
        )

    # --- Default 405 handler returning structured JSON ---
    @application.exception_handler(405)
    async def method_not_allowed_handler(request, exc):
        """Return structured JSON for 405 Method Not Allowed."""
        request_id = getattr(request.state, "request_id", "unknown")
        return JSONResponse(
            status_code=405,
            content={
                "error": "Method not allowed",
                "code": "METHOD_NOT_ALLOWED",
                "request_id": request_id,
            },
        )

    # --- Startup event ---
    @application.on_event("startup")
    async def on_startup():
        """Initialize database, Redis, KB embeddings, and log startup config."""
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

        # ── RAG pipeline bootstrap ───────────────────────────────────────────
        # 1. Embed KB into pgvector (skips if KB file hasn't changed)
        # 2. Build BM25 index in memory from stored chunks
        # Non-fatal: agent falls back to contact blurb if either step fails
        try:
            from app.core.kb_embedder import embed_kb_if_changed, embed_query
            from app.core.kb_retriever import get_retriever
            chunks_written = await embed_kb_if_changed()
            await get_retriever().build_bm25_index()
            # Warmup: load the SentenceTransformer model into memory now so the
            # first real voice query doesn't pay a ~2s cold-start penalty.
            await embed_query("warmup")
            logger.info("rag_pipeline_ready", chunks_embedded=chunks_written)
        except Exception as exc:
            logger.error("rag_pipeline_startup_failed", error=str(exc))

        logger.info(
            "application_started",
            environment=settings.environment,
            log_level=settings.log_level,
            cors_origins=settings.cors_origins,
            docs_url="/docs",
        )

    # --- Shutdown event ---
    @application.on_event("shutdown")
    async def on_shutdown():
        """Close database and Redis connections."""
        await close_db()
        await close_redis()
        logger.info("application_shutdown")

    # --- Root endpoint ---
    @application.get("/")
    async def root():
        """Root endpoint returning API info."""
        return {
            "name": "Voice Agent API",
            "version": "0.1.0",
            "docs": "/docs",
        }

    @application.get("/health")
    @application.get("/healthz")
    async def health():
        """Health check used by local scripts, Docker, and load balancers."""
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

    # --- Routers ---
    from app.api.auth import router as auth_router
    from app.api.voice import router as voice_router
    from app.api.realtime_test import router as realtime_test_router
    application.include_router(auth_router)
    application.include_router(voice_router)
    # Test rig for gpt-realtime-2 evaluation — isolated from production pipeline.
    application.include_router(realtime_test_router)

    return application


# Create the app instance (used by uvicorn)
app = create_app()
