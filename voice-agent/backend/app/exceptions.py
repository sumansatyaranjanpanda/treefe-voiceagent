"""
Custom exception hierarchy for the Voice Agent application.

All application-specific exceptions inherit from VoiceAgentError,
providing consistent structure with message, code, and details.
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


class STTError(VoiceAgentError):
    """Raised when Speech-to-Text processing fails."""

    def __init__(
        self,
        message: str = "Speech-to-text processing failed",
        code: str = "STT_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message=message, code=code, details=details)


class TTSError(VoiceAgentError):
    """Raised when Text-to-Speech synthesis fails."""

    def __init__(
        self,
        message: str = "Text-to-speech synthesis failed",
        code: str = "TTS_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message=message, code=code, details=details)


class VADError(VoiceAgentError):
    """Raised when Voice Activity Detection fails."""

    def __init__(
        self,
        message: str = "Voice Activity Detection failed",
        code: str = "VAD_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message=message, code=code, details=details)


class LLMError(VoiceAgentError):
    """
    Raised when LLM inference fails.

    Attributes:
        fallback_attempted: Whether a fallback provider was tried before raising.
    """

    def __init__(
        self,
        message: str = "LLM inference failed",
        code: str = "LLM_ERROR",
        details: dict[str, Any] | None = None,
        fallback_attempted: bool = False,
    ) -> None:
        self.fallback_attempted = fallback_attempted
        super().__init__(message=message, code=code, details=details)

    def __str__(self) -> str:
        base = super().__str__()
        if self.fallback_attempted:
            base += " (fallback attempted)"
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
