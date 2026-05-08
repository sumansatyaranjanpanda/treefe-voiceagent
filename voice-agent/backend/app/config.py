"""
Application configuration using pydantic-settings.

Loads environment variables from .env file and provides typed access
to all configuration values via a cached singleton.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# Absolute path so .env loads regardless of CWD (uvicorn launched from anywhere).
# config.py lives at backend/app/config.py, so .env is two levels up.
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

# Keys that MUST be set for the app to function. Empty values = fail-fast at boot.
REQUIRED_API_KEYS: tuple[str, ...] = ("sarvam_api_key", "groq_api_key")


class Settings(BaseSettings):
    """Voice Agent application settings."""

    model_config = SettingsConfigDict(
        env_file=_ENV_PATH,
        # utf-8-sig strips a BOM if some editor reintroduces one — defense in depth.
        env_file_encoding="utf-8-sig",
        case_sensitive=False,
        extra="ignore",
    )

    # --- API Keys ---
    sarvam_api_key: str = ""
    groq_api_key: str = ""
    openrouter_api_key: str = ""
    # Used ONLY by the /api/realtime test rig — not part of the production
    # voice pipeline. Safe to leave unset if not testing gpt-realtime-2.
    openai_api_key: str = ""

    # --- Sarvam Endpoints ---
    sarvam_stt_url: str = "https://api.sarvam.ai/speech-to-text"
    sarvam_tts_url: str = "https://api.sarvam.ai/text-to-speech"

    # --- OpenRouter ---
    openrouter_base_url: str = "https://openrouter.ai/api/v1/chat/completions"

    # --- LLM Models ---
    # Primary: Groq LPU — lowest TTFT (~400ms), best for voice
    primary_model: str = "llama-3.3-70b-versatile"
    # Fallback: OpenRouter routed to Groq LPU (provider.order in llm.py).
    # Same model class as primary (70B) so quality doesn't drop on failover.
    # If Groq is unavailable, OpenRouter falls back to other providers
    # (DeepInfra/Together) automatically — see allow_fallbacks in llm.py.
    fallback_model: str = "meta-llama/llama-3.3-70b-instruct"

    # --- Knowledge Base ---
    # Markdown file containing company knowledge — loaded into system prompt at startup.
    # Edit the file and restart the backend to refresh the agent's knowledge.
    kb_file_path: str = r"c:\Users\rajap\treefeni\identityy_knowledge_base.md"

    # --- Infrastructure ---
    redis_url: str = "redis://localhost:6379"
    database_url: str = "postgresql+asyncpg://user:pass@localhost/voiceagent"
    session_ttl_seconds: int = 1800

    # --- Auth ---
    jwt_secret: str = "changeme"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 15
    refresh_token_expire_days: int = 7

    # --- App ---
    environment: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    cors_origins: list[str] = ["http://localhost:3000"]
    max_concurrent_ws_per_user: int = 3

    # --- Audio / VAD ---
    sample_rate: int = 16000
    chunk_duration_ms: int = 100
    # Silence required to declare end-of-utterance.
    # 400ms = snappy, conversational. Combined with hysteresis (in vad.py)
    # this still forgives short "umm" pauses without dragging.
    vad_silence_threshold_ms: int = 800
    # Confirmation: require N ms of consecutive speech before declaring speech_start.
    # Filters single-spike noise (key clicks, door slams).
    vad_speech_start_confirm_ms: int = 150
    # Reject utterances shorter than this — likely noise / cough / breath.
    vad_min_utterance_ms: int = 300

    # --- Rate Limiting ---
    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60

    def missing_required_keys(self) -> list[str]:
        """Return list of REQUIRED_API_KEYS that are unset/empty."""
        return [k for k in REQUIRED_API_KEYS if not getattr(self, k, "").strip()]

    @property
    def is_production(self) -> bool:
        """Check if running in production environment."""
        return self.environment == "production"

    @property
    def is_development(self) -> bool:
        """Check if running in development environment."""
        return self.environment == "development"


@lru_cache()
def get_settings() -> Settings:
    """
    Return cached application settings singleton.

    Uses lru_cache to ensure settings are loaded from environment
    only once and reused across the application.
    """
    return Settings()
