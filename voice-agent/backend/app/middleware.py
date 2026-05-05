"""
ASGI middleware stack for the Voice Agent application.

Provides request ID injection, structured logging, centralized error
handling, and CORS configuration.
"""

import time
import uuid
from typing import Any

import structlog
from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.exceptions import VoiceAgentError, RateLimitError, AuthError
from app.logger import get_logger

logger = get_logger(__name__)


class RequestIDMiddleware(BaseHTTPMiddleware):
    """
    Injects a unique request ID into every request.

    The ID is added to:
    - structlog context (for all subsequent log entries)
    - response headers (X-Request-ID)
    - request state (for downstream access)
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))

        # Bind request_id to structlog context for this request
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        # Store on request state for downstream access
        request.state.request_id = request_id

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response


class LoggingMiddleware(BaseHTTPMiddleware):
    """
    Logs HTTP method, path, status code, and latency for every request.

    Skips logging for health check endpoints to reduce noise.
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        # Skip logging for health checks
        if request.url.path in ("/health", "/healthz"):
            return await call_next(request)

        start_time = time.perf_counter()

        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "request_failed",
                method=request.method,
                path=request.url.path,
            )
            raise

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        logger.info(
            "request_completed",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            latency_ms=latency_ms,
        )

        return response


class ErrorHandlerMiddleware(BaseHTTPMiddleware):
    """
    Catches all unhandled exceptions and returns structured JSON responses.

    Maps VoiceAgentError subclasses to appropriate HTTP status codes.
    Unknown exceptions return 500 with a generic message.
    """

    # Map exception types to HTTP status codes
    STATUS_MAP: dict[type, int] = {
        AuthError: 401,
        RateLimitError: 429,
    }

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        try:
            return await call_next(request)
        except VoiceAgentError as exc:
            status_code = self.STATUS_MAP.get(type(exc), 400)

            logger.warning(
                "application_error",
                error_code=exc.code,
                error_message=exc.message,
                error_details=exc.details,
                status_code=status_code,
            )

            # Add Retry-After header for rate limit errors
            headers: dict[str, str] = {}
            if isinstance(exc, RateLimitError) and exc.details:
                retry_after = exc.details.get("retry_after_seconds", 60)
                headers["Retry-After"] = str(retry_after)

            return self._error_response(
                status_code=status_code,
                error=exc.message,
                code=exc.code,
                request=request,
                details=exc.details,
                headers=headers,
            )
        except Exception as exc:
            logger.exception(
                "unhandled_error",
                error_type=type(exc).__name__,
                error_message=str(exc),
            )

            return self._error_response(
                status_code=500,
                error="Internal server error",
                code="INTERNAL_ERROR",
                request=request,
            )

    @staticmethod
    def _error_response(
        status_code: int,
        error: str,
        code: str,
        request: Request,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> JSONResponse:
        """Build a structured JSON error response."""
        request_id = getattr(request.state, "request_id", "unknown")

        body: dict[str, Any] = {
            "error": error,
            "code": code,
            "request_id": request_id,
        }
        if details:
            body["details"] = details

        return JSONResponse(status_code=status_code, content=body, headers=headers or {})


def setup_cors(app: Any) -> None:
    """
    Configure CORS middleware with settings from environment.

    Args:
        app: The FastAPI application instance.
    """
    settings = get_settings()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
