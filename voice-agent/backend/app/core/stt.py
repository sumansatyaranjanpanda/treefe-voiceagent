"""
Sarvam AI Speech-to-Text client.

Uses Sarvam Saaras v3 API for multilingual Indian language transcription.
Supports 11 Indian languages with automatic fallback to Hindi.
"""

import base64
import io
import time
import wave
from dataclasses import dataclass

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.config import get_settings
from app.exceptions import STTError
from app.logger import get_logger

logger = get_logger(__name__)

# Supported languages for Sarvam Saaras v3
SUPPORTED_LANGUAGES = frozenset({
    "hi-IN", "en-IN", "ta-IN", "te-IN", "kn-IN",
    "ml-IN", "mr-IN", "bn-IN", "gu-IN", "pa-IN", "or-IN",
})

MIN_AUDIO_BYTES = 500


class STTRateLimitRetry(Exception):
    """Internal retry signal for provider-side STT rate limits."""

    def __init__(self, body: str, retry_after_seconds: float = 20.0) -> None:
        self.body = body
        self.retry_after_seconds = retry_after_seconds
        super().__init__("Sarvam STT 429 rate limited")


@dataclass
class STTResult:
    """Result from speech-to-text transcription."""
    text: str
    language_code: str
    confidence: float
    duration_ms: float


class SarvamSTTClient:
    """
    Async client for Sarvam Saaras v3 Speech-to-Text API.

    Features:
    - Audio validation (minimum byte check)
    - Language fallback to hi-IN for unsupported languages
    - Retry with exponential backoff on network errors
    - Structured logging for every transcription
    """

    def __init__(self) -> None:
        """Initialize the STT client with settings."""
        self._settings = get_settings()
        self._client = httpx.AsyncClient(timeout=30.0)
        self._rate_limited_until: float = 0.0

    def _validate_language(self, language_code: str) -> str:
        """
        Validate and return a supported language code.

        Falls back to hi-IN with a warning if unsupported.
        """
        if language_code == "auto":
            return "hi-IN"
        if language_code not in SUPPORTED_LANGUAGES:
            logger.warning(
                "unsupported_language_fallback",
                requested=language_code,
                fallback="hi-IN",
            )
            return "hi-IN"
        return language_code

    def _pcm_to_wav(self, pcm_bytes: bytes) -> bytes:
        """
        Wrap raw PCM16 bytes into a WAV container.

        Args:
            pcm_bytes: Raw 16-bit PCM audio at 16kHz mono.

        Returns:
            WAV file bytes.
        """
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(self._settings.sample_rate)
            wf.writeframes(pcm_bytes)
        return buf.getvalue()

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((
            httpx.TimeoutException,
            httpx.ConnectError,
            STTRateLimitRetry,
        )),
        reraise=True,
    )
    async def _call_api(self, wav_bytes: bytes, language_code: str) -> dict:
        """
        Make the HTTP request to Sarvam STT API with retry.

        Args:
            wav_bytes: WAV audio bytes.
            language_code: Target language code.

        Returns:
            Parsed JSON response.

        Raises:
            STTError: On non-200 response or unexpected errors.
        """
        start = time.perf_counter()

        try:
            response = await self._client.post(
                self._settings.sarvam_stt_url,
                headers={
                    "api-subscription-key": self._settings.sarvam_api_key,
                },
                files={
                    "file": ("audio.wav", wav_bytes, "audio/wav"),
                },
                data={
                    "language_code": language_code,
                    "model": "saaras:v3",
                },
            )

            latency_ms = round((time.perf_counter() - start) * 1000, 2)

            if response.status_code == 429:
                body_preview = response.text[:200] if response.text else "empty"
                retry_after = response.headers.get("Retry-After")
                try:
                    retry_after_seconds = float(retry_after) if retry_after else 20.0
                except ValueError:
                    retry_after_seconds = 20.0
                logger.warning(
                    "stt_rate_limited_retrying",
                    latency_ms=latency_ms,
                    body=body_preview,
                    retry_after_seconds=retry_after_seconds,
                )
                raise STTRateLimitRetry(
                    body=body_preview,
                    retry_after_seconds=retry_after_seconds,
                )

            if response.status_code != 200:
                body_preview = response.text[:200] if response.text else "empty"
                logger.error(
                    "stt_api_error",
                    status_code=response.status_code,
                    body=body_preview,
                    latency_ms=latency_ms,
                )
                raise STTError(
                    message=f"Sarvam STT returned {response.status_code}",
                    code="STT_API_ERROR",
                    details={
                        "status_code": response.status_code,
                        "body": body_preview,
                    },
                )

            data = response.json()
            logger.info(
                "stt_api_success",
                latency_ms=latency_ms,
                language=language_code,
            )
            return data

        except (httpx.TimeoutException, httpx.ConnectError, STTRateLimitRetry):
            # Let tenacity retry these
            raise
        except STTError:
            # Don't wrap our own errors
            raise
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.error(
                "stt_unexpected_error",
                error=str(exc),
                error_type=type(exc).__name__,
                latency_ms=latency_ms,
            )
            raise STTError(
                message=f"STT request failed: {exc}",
                details={"error_type": type(exc).__name__},
            )

    async def transcribe(
        self,
        audio_bytes: bytes,
        language_hint: str = "auto",
    ) -> STTResult:
        """
        Transcribe audio bytes to text using Sarvam Saaras v3.

        Args:
            audio_bytes: Raw PCM16 audio at 16kHz mono, or WAV bytes.
            language_hint: Language code hint (e.g. 'hi-IN'). 'auto' defaults to hi-IN.

        Returns:
            STTResult with text, detected language, confidence, and duration.

        Raises:
            STTError: If audio is too short or API call fails.
        """
        # Validate minimum audio size
        if len(audio_bytes) < MIN_AUDIO_BYTES:
            raise STTError(
                message=f"Audio too short: {len(audio_bytes)} bytes (min {MIN_AUDIO_BYTES})",
                code="STT_AUDIO_TOO_SHORT",
                details={"audio_bytes": len(audio_bytes), "min_required": MIN_AUDIO_BYTES},
            )

        language_code = self._validate_language(language_hint)

        now = time.time()
        if now < self._rate_limited_until:
            retry_after = round(self._rate_limited_until - now, 1)
            raise STTError(
                message="Speech recognition is temporarily rate limited. Please try again in a few seconds.",
                code="STT_RATE_LIMITED",
                details={"retry_after_seconds": retry_after},
            )

        # Check if audio is already WAV (starts with RIFF header)
        if audio_bytes[:4] == b"RIFF":
            wav_bytes = audio_bytes
        else:
            wav_bytes = self._pcm_to_wav(audio_bytes)

        start = time.perf_counter()
        try:
            data = await self._call_api(wav_bytes, language_code)
        except STTRateLimitRetry as exc:
            cooldown = max(10.0, min(exc.retry_after_seconds, 60.0))
            self._rate_limited_until = time.time() + cooldown
            logger.warning(
                "stt_rate_limited_circuit_open",
                cooldown_seconds=cooldown,
                body=exc.body,
            )
            raise STTError(
                message="Speech recognition is temporarily rate limited. Please try again in a few seconds.",
                code="STT_RATE_LIMITED",
                details={
                    "provider": "sarvam",
                    "retry_after_seconds": cooldown,
                    "body": exc.body,
                },
            )
        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            raise STTError(
                message=f"STT network request failed: {exc}",
                code="STT_NETWORK_ERROR",
                details={"error_type": type(exc).__name__},
            )
        total_ms = round((time.perf_counter() - start) * 1000, 2)

        # Parse response
        transcript = data.get("transcript", "")
        detected_lang = data.get("language_code", language_code)

        # Empty transcript is valid (silence)
        if not transcript:
            logger.warning(
                "stt_empty_transcript",
                language=detected_lang,
                duration_ms=total_ms,
            )

        word_count = len(transcript.split()) if transcript else 0
        logger.info(
            "stt_transcription_complete",
            text_preview=transcript[:80] if transcript else "(empty)",
            detected_language=detected_lang,
            word_count=word_count,
            duration_ms=total_ms,
        )

        return STTResult(
            text=transcript,
            language_code=detected_lang,
            confidence=data.get("confidence", 0.0),
            duration_ms=total_ms,
        )

    async def close(self) -> None:
        """Close the HTTP client."""
        await self._client.aclose()


# Module-level singleton
_stt_client: SarvamSTTClient | None = None


def get_stt_client() -> SarvamSTTClient:
    """Get or create the singleton STT client."""
    global _stt_client
    if _stt_client is None:
        _stt_client = SarvamSTTClient()
    return _stt_client
