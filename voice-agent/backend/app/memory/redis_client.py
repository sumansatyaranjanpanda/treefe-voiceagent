"""
Async Redis client with helper functions and rate limiting.

Provides a singleton Redis connection pool with JSON serialization helpers
and a sliding-window rate limiter using sorted sets.
"""

import json
import time
from datetime import datetime, timezone
from typing import Any

import redis.asyncio as aioredis

from app.config import get_settings
from app.exceptions import RateLimitError
from app.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Singleton Redis Client
# ---------------------------------------------------------------------------

_redis_client: aioredis.Redis | None = None


async def get_redis() -> aioredis.Redis:
    """
    Return a cached async Redis client (singleton).

    Creates the connection pool on first call. Subsequent calls
    return the same client instance.
    """
    global _redis_client
    if _redis_client is None:
        settings = get_settings()
        _redis_client = aioredis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
            max_connections=20,
        )
        # Verify connectivity
        try:
            await _redis_client.ping()
            logger.info("redis_connected", url=settings.redis_url)
        except Exception as exc:
            logger.error("redis_connection_failed", error=str(exc))
            _redis_client = None
            raise
    return _redis_client


async def close_redis() -> None:
    """Close the Redis connection pool. Call during app shutdown."""
    global _redis_client
    if _redis_client is not None:
        await _redis_client.close()
        logger.info("redis_connection_closed")
        _redis_client = None


# ---------------------------------------------------------------------------
# JSON Helpers
# ---------------------------------------------------------------------------


async def setex_json(key: str, value: Any, ttl_seconds: int) -> None:
    """
    Serialize value as JSON and store with TTL.

    Args:
        key: Redis key.
        value: Any JSON-serializable value.
        ttl_seconds: Time-to-live in seconds.
    """
    try:
        client = await get_redis()
        await client.setex(key, ttl_seconds, json.dumps(value))
    except Exception as exc:
        logger.error("redis_setex_json_failed", key=key, error=str(exc))
        raise


async def get_json(key: str) -> Any | None:
    """
    Retrieve a key and deserialize from JSON.

    Args:
        key: Redis key.

    Returns:
        Deserialized value, or None if key doesn't exist.
    """
    try:
        client = await get_redis()
        raw = await client.get(key)
        if raw is None:
            return None
        return json.loads(raw)
    except Exception as exc:
        logger.error("redis_get_json_failed", key=key, error=str(exc))
        raise


async def delete(key: str) -> bool:
    """
    Delete a key from Redis.

    Args:
        key: Redis key.

    Returns:
        True if the key was deleted, False if it didn't exist.
    """
    try:
        client = await get_redis()
        result = await client.delete(key)
        return result > 0
    except Exception as exc:
        logger.error("redis_delete_failed", key=key, error=str(exc))
        raise


async def incr_with_ttl(key: str, ttl_seconds: int) -> int:
    """
    Increment a counter key. Sets TTL on first creation.

    Args:
        key: Redis key.
        ttl_seconds: TTL to set if the key is new.

    Returns:
        The new counter value after increment.
    """
    try:
        client = await get_redis()
        pipe = client.pipeline()
        pipe.incr(key)
        pipe.ttl(key)
        results = await pipe.execute()
        count = results[0]
        current_ttl = results[1]

        # Set TTL only if key is new (no TTL set yet)
        if current_ttl == -1:
            await client.expire(key, ttl_seconds)

        return count
    except Exception as exc:
        logger.error("redis_incr_with_ttl_failed", key=key, error=str(exc))
        raise


# ---------------------------------------------------------------------------
# Rate Limiter (Sliding Window using Sorted Sets)
# ---------------------------------------------------------------------------


async def check_rate_limit(
    user_id: str,
    limit: int = 60,
    window_seconds: int = 60,
) -> tuple[bool, int, datetime]:
    """
    Check if a user has exceeded their rate limit using a sliding window.

    Uses a Redis sorted set where each member is a unique request timestamp
    and the score is the timestamp value. Old entries outside the window
    are pruned on each call.

    Args:
        user_id: Unique user identifier.
        limit: Maximum allowed requests in the window.
        window_seconds: Size of the sliding window in seconds.

    Returns:
        Tuple of (allowed, remaining, reset_at).

    Raises:
        RateLimitError: If the rate limit is exceeded.
    """
    try:
        client = await get_redis()
        key = f"rate_limit:{user_id}"
        now = time.time()
        window_start = now - window_seconds

        pipe = client.pipeline()

        # Remove entries outside the current window
        pipe.zremrangebyscore(key, "-inf", window_start)

        # Count current entries in window
        pipe.zcard(key)

        # Add current request
        pipe.zadd(key, {f"{now}:{id(now)}": now})

        # Ensure the key expires eventually (cleanup)
        pipe.expire(key, window_seconds + 1)

        results = await pipe.execute()
        current_count = results[1]  # zcard result (before adding this request)

        remaining = max(0, limit - current_count - 1)
        reset_at = datetime.fromtimestamp(now + window_seconds, tz=timezone.utc)

        if current_count >= limit:
            # Remove the request we just added since it's denied
            await client.zrem(key, f"{now}:{id(now)}")

            logger.warning(
                "rate_limit_exceeded",
                user_id=user_id,
                current_count=current_count,
                limit=limit,
            )
            raise RateLimitError(
                message=f"Rate limit exceeded: {current_count}/{limit} requests in {window_seconds}s",
                details={
                    "limit": limit,
                    "current": current_count,
                    "window_seconds": window_seconds,
                    "reset_at": reset_at.isoformat(),
                },
            )

        return True, remaining, reset_at

    except RateLimitError:
        raise
    except Exception as exc:
        logger.error("rate_limit_check_failed", user_id=user_id, error=str(exc))
        raise
