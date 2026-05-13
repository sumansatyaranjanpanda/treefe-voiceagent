"""
Application configuration using pydantic-settings.

OpenAI Realtime architecture: backend mints ephemeral tokens and serves
KB tool calls; audio flows browser ↔ OpenAI directly via WebRTC.
We don't need Sarvam/Groq/OpenRouter keys anymore — only OpenAI.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# Absolute path so .env loads regardless of CWD (uvicorn launched from anywhere).
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

# Keys that MUST be set for the app to function. Empty values = fail-fast at boot.
REQUIRED_API_KEYS: tuple[str, ...] = ("openai_api_key",)


class Settings(BaseSettings):
    """Voice Agent application settings."""

    model_config = SettingsConfigDict(
        env_file=_ENV_PATH,
        # utf-8-sig strips a BOM if some editor reintroduces one — defense in depth.
        env_file_encoding="utf-8-sig",
        case_sensitive=False,
        extra="ignore",
    )

    # ── API Keys ────────────────────────────────────────────────────────────
    openai_api_key: str = ""

    # ── OpenAI Realtime ─────────────────────────────────────────────────────
    # We commit to gpt-realtime-mini: strong Indic support, ~5x cheaper than
    # gpt-realtime-2, and our quality testing showed it's good enough for KB
    # tool calling. If you ever want to upgrade, change this in one place.
    openai_realtime_model: str = "gpt-realtime-mini"
    openai_realtime_url: str = "https://api.openai.com/v1/realtime/client_secrets"

    # ── Knowledge Base ──────────────────────────────────────────────────────
    # Markdown file containing company knowledge — embedded into pgvector at
    # startup. Edit the file and restart to refresh.
    # Set KB_FILE_PATH in backend/.env (local dev) or via docker-compose.yml
    # (container). The default below is a portable fallback for local dev.
    kb_file_path: str = str(Path(__file__).resolve().parents[3] / "identityy_knowledge_base.md")

    # ── Infrastructure ──────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379"
    database_url: str = "postgresql+asyncpg://user:pass@localhost/voiceagent"

    # ── Auth (JWT) ──────────────────────────────────────────────────────────
    jwt_secret: str = "changeme"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 15
    refresh_token_expire_days: int = 7

    # ── Realtime usage caps ─────────────────────────────────────────────────
    # Per-user concurrent realtime sessions. 1 keeps cost predictable; raise
    # for power users behind feature flag.
    max_concurrent_realtime_per_user: int = 1
    # Daily minute cap per user. gpt-realtime-mini ≈ $0.10-0.20/min, so
    # 10 min/day caps each user at ~$1.50-3/day.
    daily_minute_cap_per_user: int = 10
    # Global concurrent realtime sessions across the whole instance.
    # Hard ceiling to prevent surprise OpenAI bills during a traffic spike.
    max_global_concurrent_realtime: int = 50

    # ── App ─────────────────────────────────────────────────────────────────
    environment: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    cors_origins: list[str] = ["http://localhost:3000"]

    # ── Rate Limiting ───────────────────────────────────────────────────────
    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60

    def missing_required_keys(self) -> list[str]:
        """Return list of REQUIRED_API_KEYS that are unset/empty."""
        return [k for k in REQUIRED_API_KEYS if not getattr(self, k, "").strip()]

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def is_development(self) -> bool:
        return self.environment == "development"


@lru_cache()
def get_settings() -> Settings:
    """Return cached application settings singleton."""
    return Settings()


def reload_settings() -> Settings:
    """Bust the cache and return fresh settings — call this in tests or after .env edits."""
    get_settings.cache_clear()
    return get_settings()
