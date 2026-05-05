"""
Rate limiting middleware and dependency for voice agent API.

Uses Redis fixed-window counters keyed by:
  rate:{user_id}:{endpoint}:{minute_bucket}

Limits (per minute):
  - WS new connections : 10
  - STT calls          : 60
  - General API        : 100

On limit exceeded → raises RateLimitException which the global
exception handler converts to HTTP 429 + Retry-After header.
"""

import time
from typing import Literal

from app.exceptions import RateLimitError
from app.logger import get_logger
from app.memory.redis_client import get_redis

logger = get_logger(__name__)

# Limits per endpoint group (requests per 60 second window)
RATE_LIMITS: dict[str, int] = {
    "ws_connect": 10,
    "stt": 60,
    "general": 100,
}


def _minute_bucket() -> int:
    """Return the current minute bucket (epoch // 60)."""
    return int(time.time()) // 60


def _rate_key(user_id: str, endpoint: str) -> str:
    """Build a Redis key scoped to user + endpoint + current minute."""
    return f"rate:{user_id}:{endpoint}:{_minute_bucket()}"


async def check_rate_limit(
    user_id: str,
    endpoint: Literal["ws_connect", "stt", "general"] = "general",
) -> None:
    """
    Atomically increment and check the rate limit for a user+endpoint.

    Args:
        user_id: The authenticated user's ID.
        endpoint: One of 'ws_connect', 'stt', or 'general'.

    Raises:
        RateLimitError: If the user has exceeded the limit for this minute.
    """
    limit = RATE_LIMITS.get(endpoint, 100)
    key = _rate_key(user_id, endpoint)

    redis = await get_redis()

    # Atomic INCR + EXPIRE pipeline
    pipe = redis.pipeline()
    pipe.incr(key)
    pipe.expire(key, 60)   # window expires after 60s
    results = await pipe.execute()

    count = results[0]

    if count > limit:
        retry_after = 60 - (int(time.time()) % 60)
        logger.warning(
            "rate_limit_exceeded",
            user_id=user_id,
            endpoint=endpoint,
            count=count,
            limit=limit,
            retry_after=retry_after,
        )
        raise RateLimitError(
            message=f"Rate limit exceeded: {count}/{limit} requests/min on '{endpoint}'",
            details={
                "limit": limit,
                "count": count,
                "endpoint": endpoint,
                "retry_after_seconds": retry_after,
            },
        )

    logger.debug(
        "rate_limit_ok",
        user_id=user_id,
        endpoint=endpoint,
        count=count,
        limit=limit,
    )
