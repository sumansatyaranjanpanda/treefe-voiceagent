"""
Session Manager — Redis-backed voice session lifecycle.

Every WebSocket connection owns one session.
Sessions auto-expire after 30 min of inactivity (TTL refreshed on each turn).
Conversation history is kept in a separate Redis list (LPUSH + LTRIM to 10 turns).
"""

import json
import time
import uuid
from datetime import datetime, timezone

from app.config import get_settings
from app.exceptions import SessionError
from app.logger import get_logger
from app.memory.redis_client import get_redis

logger = get_logger(__name__)


def _session_key(session_id: str) -> str:
    return f"session:{session_id}"


def _history_key(session_id: str) -> str:
    return f"history:{session_id}"


class SessionManager:
    """Manages voice session lifecycle in Redis."""

    def __init__(self) -> None:
        self._settings = get_settings()
        self._ttl = self._settings.session_ttl_seconds

    # ------------------------------------------------------------------
    # Session CRUD
    # ------------------------------------------------------------------

    async def create_session(self, user_id: str, language: str = "hi-IN") -> dict:
        """
        Create a new voice session and store it in Redis with TTL.

        Returns:
            Session dict with id, user_id, language, turn_count, created_at.
        """
        session_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()

        session = {
            "id": session_id,
            "user_id": user_id,
            "language": language,
            "turn_count": 0,
            "created_at": now,
            "last_active": now,
        }

        redis = await get_redis()
        await redis.setex(_session_key(session_id), self._ttl, json.dumps(session))

        logger.info(
            "session_created",
            session_id=session_id,
            user_id=user_id,
            language=language,
        )
        return session

    async def get_session(self, session_id: str) -> dict:
        """
        Retrieve a session by ID.

        Raises:
            SessionError: If the session does not exist or has expired.
        """
        redis = await get_redis()
        raw = await redis.get(_session_key(session_id))

        if raw is None:
            raise SessionError(
                message=f"Session {session_id} not found or expired",
                details={"session_id": session_id},
            )

        return json.loads(raw)

    async def update_session(self, session_id: str, updates: dict) -> dict:
        """
        Apply updates to session fields and refresh TTL.

        Args:
            session_id: Target session.
            updates: Dict of fields to merge into the session.

        Returns:
            Updated session dict.
        """
        session = await self.get_session(session_id)
        session.update(updates)
        session["last_active"] = datetime.now(timezone.utc).isoformat()

        redis = await get_redis()
        await redis.setex(_session_key(session_id), self._ttl, json.dumps(session))

        return session

    async def end_session(self, session_id: str) -> None:
        """
        Delete both the session key and its history key from Redis.
        Must be called from the WebSocket finally block.
        """
        redis = await get_redis()
        deleted = await redis.delete(_session_key(session_id), _history_key(session_id))

        logger.info(
            "session_ended",
            session_id=session_id,
            keys_deleted=deleted,
        )

    # ------------------------------------------------------------------
    # Conversation History
    # ------------------------------------------------------------------

    async def add_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        language: str,
        latency_ms: float = 0.0,
    ) -> None:
        """
        Append a conversation turn to the session history.

        Uses LPUSH + LTRIM to keep only the last 10 turns.
        TTL is refreshed so history expires with the session.

        Args:
            session_id: Target session.
            role: 'user' or 'assistant'.
            content: Turn text content.
            language: Language code (e.g. 'hi-IN').
            latency_ms: Optional latency for the turn (for analytics).
        """
        turn = {
            "role": role,
            "content": content,
            "language": language,
            "latency_ms": latency_ms,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        redis = await get_redis()
        key = _history_key(session_id)

        pipe = redis.pipeline()
        pipe.lpush(key, json.dumps(turn))
        pipe.ltrim(key, 0, 9)          # keep newest 10
        pipe.expire(key, self._ttl)    # refresh TTL
        await pipe.execute()

        # Also bump session turn_count + last_active
        await self.update_session(
            session_id, {"turn_count": turn.get("turn_count", 0)}
        )

    async def get_history(self, session_id: str, limit: int = 10) -> list[dict]:
        """
        Return conversation history oldest-first.

        Args:
            session_id: Target session.
            limit: Max turns to return (default 10).

        Returns:
            List of turn dicts, oldest turn first.
        """
        redis = await get_redis()
        raw_turns = await redis.lrange(_history_key(session_id), 0, limit - 1)

        # lrange returns newest-first (LPUSH order), so reverse for chronological order
        turns = [json.loads(t) for t in reversed(raw_turns)]
        return turns

    # ------------------------------------------------------------------
    # Concurrent WebSocket slot tracking
    # ------------------------------------------------------------------

    async def acquire_ws_slot(self, user_id: str) -> bool:
        """
        Atomically increment WS connection count for a user.

        Returns:
            True if slot acquired, False if user already at the limit.
        """
        redis = await get_redis()
        key = f"ws_slots:{user_id}"
        max_slots = self._settings.max_concurrent_ws_per_user

        # INCR + check atomically
        count = await redis.incr(key)
        await redis.expire(key, self._ttl)

        if count > max_slots:
            # Over limit — decrement back and reject
            await redis.decr(key)
            logger.warning(
                "ws_slot_limit_reached",
                user_id=user_id,
                current=count - 1,
                limit=max_slots,
            )
            return False

        logger.info("ws_slot_acquired", user_id=user_id, slot=count)
        return True

    async def release_ws_slot(self, user_id: str) -> None:
        """Decrement WS connection count when a WebSocket closes."""
        redis = await get_redis()
        key = f"ws_slots:{user_id}"
        new_val = await redis.decr(key)
        # Guard against going negative
        if new_val < 0:
            await redis.set(key, 0)
        logger.info("ws_slot_released", user_id=user_id)
