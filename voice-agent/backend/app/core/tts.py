"""
Sarvam AI Text-to-Speech client.

Uses Sarvam Bulbul v3 API to stream AI speech from text.
Supports streaming by chunks based on sentence boundaries to minimize TTFB.
"""

import asyncio
import hashlib
import time
from typing import AsyncGenerator
import re
import base64

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.config import get_settings
from app.exceptions import TTSError
from app.logger import get_logger
from app.memory.redis_client import get_redis

logger = get_logger(__name__)

# Map language codes to Bulbul v3 supported voices.
# Sarvam updated their speaker list — `meera` and `arvind` are no longer available.
# Available speakers (as of 2026-05): anushka, abhilash, manisha, vidya, arya,
# karun, hitesh, aditya, ritu, priya, neha, rahul, pooja, rohan, simran, kavya, ...
LANGUAGE_TO_VOICE = {
    "hi-IN": "ratan",
    "en-IN": "vidya",
    "bn-IN": "ratan",
    "gu-IN": "ratan",
    "kn-IN": "ratan",
    "ml-IN": "ratan",
    "mr-IN": "ratan",
    "or-IN": "ratan",
    "pa-IN": "ratan",
    "ta-IN": "ratan",
    "te-IN": "ratan",
}

_TTS_TEXT_REPLACEMENTS = {
    "Identityy": "आइडेंटिटी",
    "identityy": "आइडेंटिटी",
    "Treefe": "ट्रीफे",
    "treefe": "ट्रीफे",
    "Adda": "अड्डा",
    "adda": "अड्डा",
    "i Pro": "आई प्रो",
    "I Pro": "आई प्रो",
    "Aindra": "ऐंद्रा",
    "aindra": "ऐंद्रा",
}


def normalize_text_for_tts(text: str, language: str) -> str:
    """
    Clean LLM text before TTS.

    The LLM is instructed not to emit markdown, but this keeps TTS robust when
    occasional formatting, symbols, or inconsistent brand spellings slip in.
    """
    cleaned = text.strip()
    if not cleaned:
        return ""

    cleaned = re.sub(r"[*_`#>\[\]{}]", "", cleaned)
    cleaned = re.sub(r"^\s*[-•]+\s*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)

    if language.startswith("hi"):
        for source, target in _TTS_TEXT_REPLACEMENTS.items():
            cleaned = cleaned.replace(source, target)
        cleaned = cleaned.replace("/", " या ")
        cleaned = cleaned.replace("&", " और ")

    return cleaned.strip()


def estimate_wav_duration_ms(audio_bytes: bytes) -> float | None:
    """Return WAV duration in milliseconds when the response is WAV bytes."""
    if not audio_bytes.startswith(b"RIFF"):
        return None
    try:
        import io
        import wave

        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate <= 0:
                return None
            return round((frames / rate) * 1000, 1)
    except Exception:
        return None


class SarvamTTSClient:
    """Async client for Sarvam Bulbul v3 Text-to-Speech API."""

    def __init__(self) -> None:
        """Initialize TTS client with HTTP client."""
        self._settings = get_settings()
        self._client = httpx.AsyncClient(timeout=15.0)

    def _get_cache_key(self, text: str, language: str) -> str:
        """Generate a deterministic cache key for text and language."""
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        # v2 stores audio as base64 text because the shared Redis client is
        # configured with decode_responses=True.
        return f"tts_cache_v2:{language}:{text_hash}"

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
        reraise=True,
    )
    async def synthesize(
        self, text: str, language: str = "hi-IN", speaker: str | None = None
    ) -> bytes:
        """
        Synthesize text to speech using Sarvam AI API.
        
        Args:
            text: The text to synthesize.
            language: Target language code (e.g. hi-IN).
            speaker: Speaker name (if None, auto-selected based on language).
            
        Returns:
            Raw audio bytes (WAV).
            
        Raises:
            TTSError: If API fails or returns error.
        """
        text = normalize_text_for_tts(text, language)
        if not text:
            return b""
            
        start = time.perf_counter()
        
        # Determine voice
        voice = speaker or LANGUAGE_TO_VOICE.get(language, "ratan")
        
        # Check cache
        cache_key = self._get_cache_key(text, language)
        try:
            redis = await get_redis()
            cached_audio = await redis.get(cache_key)
            if cached_audio:
                latency_ms = round((time.perf_counter() - start) * 1000, 2)
                logger.info(
                    "tts_cache_hit", 
                    latency_ms=latency_ms,
                    text_len=len(text)
                )
                return base64.b64decode(cached_audio.encode("ascii"))
        except Exception as e:
            logger.warning("tts_cache_error", error=str(e))
            
        try:
            payload = {
                "inputs": [text],
                "target_language_code": language,
                "speaker": voice,
                "model": "bulbul:v3",
                "speech_sample_rate": self._settings.sample_rate
            }
            
            response = await self._client.post(
                self._settings.sarvam_tts_url,
                headers={"api-subscription-key": self._settings.sarvam_api_key},
                json=payload
            )
            
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            
            if response.status_code != 200:
                logger.error(
                    "tts_api_error",
                    status_code=response.status_code,
                    body=response.text[:200],
                    latency_ms=latency_ms
                )
                raise TTSError(
                    message=f"Sarvam TTS failed with {response.status_code}",
                    details={"status": response.status_code, "body": response.text[:200]}
                )
                
            data = response.json()
            if not data.get("audios"):
                raise TTSError("Sarvam TTS returned empty audios array")
                
            audio_bytes = base64.b64decode(data["audios"][0])
            
            logger.info(
                "tts_api_success",
                latency_ms=latency_ms,
                voice=voice,
                text_len=len(text),
                bytes_len=len(audio_bytes),
                audio_duration_ms=estimate_wav_duration_ms(audio_bytes),
            )
            
            # Cache the result for 1 hour
            try:
                redis = await get_redis()
                await redis.setex(
                    cache_key,
                    3600,
                    base64.b64encode(audio_bytes).decode("ascii"),
                )
            except Exception as e:
                logger.warning("tts_cache_set_error", error=str(e))
                
            return audio_bytes
            
        except (httpx.TimeoutException, httpx.ConnectError):
            raise
        except TTSError:
            raise
        except Exception as e:
            raise TTSError(f"TTS synthesis failed: {e}")

    async def stream_from_text(
        self, token_gen: AsyncGenerator[str, None], language_code: str, session_id: str
    ) -> AsyncGenerator[bytes, None]:
        """
        Stream audio synthesizing as text comes in — optimized for low TTFT.

        Strategy:
          - First chunk is shipped quickly.
          - Later chunks are small phrase-sized pieces instead of full
            sentences, so audio arrives steadily.
          - TTS calls are pipelined one chunk ahead to reduce playback gaps.

        Args:
            token_gen: Async generator yielding LLM text tokens.
            language_code: Target language code.
            session_id: The session ID for logging.

        Yields:
            Audio chunks (WAV bytes) as they are synthesized.
        """
        FIRST_CHUNK_MIN_CHARS = 24
        TARGET_CHUNK_CHARS = 52
        MAX_CHUNK_CHARS = 72
        PUNCTUATION_PATTERN = re.compile(r"[,;:।.!?\n]+")

        buffer = ""
        first_audio_yielded = False
        pending: list[tuple[str, asyncio.Task[bytes | None]]] = []

        def _find_cutoff(text: str, min_chars: int, target_chars: int) -> int:
            """Find a natural phrase boundary in the buffered text."""
            if len(text) < min_chars:
                return -1

            search_limit = min(len(text), target_chars)
            best_punct = -1
            for match in PUNCTUATION_PATTERN.finditer(text[: search_limit + 12]):
                if match.end() >= min_chars:
                    best_punct = match.end()
                    break
            if best_punct > 0:
                return best_punct

            if len(text) >= target_chars:
                space_idx = text.rfind(" ", 0, min(len(text), target_chars + 12))
                if space_idx >= min_chars:
                    return space_idx + 1

            if len(text) >= MAX_CHUNK_CHARS:
                return MAX_CHUNK_CHARS

            return -1

        async def _flush(text: str) -> bytes | None:
            """Synthesize one chunk; never raises."""
            text = normalize_text_for_tts(text, language_code)
            if len(text) < 2:
                return None
            try:
                started = time.perf_counter()
                audio = await self.synthesize(text, language_code)
                logger.info(
                    "tts_chunk_ready",
                    session_id=session_id,
                    chars=len(text),
                    synth_ms=round((time.perf_counter() - started) * 1000, 1),
                    audio_duration_ms=estimate_wav_duration_ms(audio),
                )
                return audio
            except TTSError as e:
                logger.error("tts_stream_error", error=str(e), session_id=session_id)
                return None

        def _schedule(text: str) -> None:
            text = text.strip()
            if len(text) < 2:
                return
            pending.append((text, asyncio.create_task(_flush(text))))

        async def _drain_one() -> bytes | None:
            text, task = pending.pop(0)
            try:
                return await task
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error(
                    "tts_chunk_task_error",
                    session_id=session_id,
                    text_preview=text[:60],
                    error=str(exc),
                )
                return None

        try:
            async for token in token_gen:
                buffer += token

                while True:
                    min_chars = (
                        FIRST_CHUNK_MIN_CHARS
                        if not first_audio_yielded and not pending
                        else TARGET_CHUNK_CHARS
                    )
                    cutoff = _find_cutoff(buffer, min_chars, TARGET_CHUNK_CHARS)
                    if cutoff <= 0:
                        break
                    _schedule(buffer[:cutoff])
                    buffer = buffer[cutoff:]

                    if not first_audio_yielded:
                        audio = await _drain_one()
                        if audio:
                            logger.info(
                                "tts_first_audio",
                                session_id=session_id,
                                chars=cutoff,
                            )
                            first_audio_yielded = True
                            yield audio
                    elif len(pending) >= 2:
                        audio = await _drain_one()
                        if audio:
                            yield audio

            if buffer.strip():
                _schedule(buffer)

            while pending:
                audio = await _drain_one()
                if audio:
                    if not first_audio_yielded:
                        logger.info(
                            "tts_first_audio",
                            session_id=session_id,
                            chars=len(buffer),
                        )
                        first_audio_yielded = True
                    yield audio

        except asyncio.CancelledError:
            for _, task in pending:
                task.cancel()
            raise

    async def close(self) -> None:
        """Close the HTTP client."""
        await self._client.aclose()


# Module-level singleton
_tts_client: SarvamTTSClient | None = None


def get_tts_client() -> SarvamTTSClient:
    """Get or create the singleton TTS client."""
    global _tts_client
    if _tts_client is None:
        _tts_client = SarvamTTSClient()
    return _tts_client
