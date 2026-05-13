"""
Custom exception hierarchy for the Voice Agent application.

Stripped to only what the realtime architecture needs. STT/TTS/VAD/LLM
errors lived in the deleted Sarvam pipeline; we don't raise those anymore.
"""

from typing import Any


class VoiceAgentError(Exception):
    """Base exception for all Voice Agent errors."""

    def __init__(
        self,
        message: str = "An unexpected error occurred",
        code: str = "VOICE_AGENT_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        self.message = message
        self.code = code
        self.details = details or {}
        super().__init__(self.message)

    def __str__(self) -> str:
        base = f"[{self.code}] {self.message}"
        if self.details:
            base += f" | details={self.details}"
        return base


class SessionError(VoiceAgentError):
    """Raised when session management operations fail."""

    def __init__(
        self,
        message: str = "Session operation failed",
        code: str = "SESSION_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message=message, code=code, details=details)


class RateLimitError(VoiceAgentError):
    """Raised when a user exceeds their rate limit."""

    def __init__(
        self,
        message: str = "Rate limit exceeded",
        code: str = "RATE_LIMIT_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message=message, code=code, details=details)


class AuthError(VoiceAgentError):
    """Raised when authentication or authorization fails."""

    def __init__(
        self,
        message: str = "Authentication failed",
        code: str = "AUTH_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message=message, code=code, details=details)
