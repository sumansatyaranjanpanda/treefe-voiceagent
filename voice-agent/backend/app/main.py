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
from app.db.postgres import init_db, close_db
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
        """Initialize database, Redis, and log startup config."""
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

    # --- Routers ---
    from app.api.auth import router as auth_router
    from app.api.voice import router as voice_router
    application.include_router(auth_router)
    application.include_router(voice_router)

    return application


# Create the app instance (used by uvicorn)
app = create_app()
