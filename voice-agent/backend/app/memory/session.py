"""
Realtime Session Manager — Redis-backed concurrency + usage tracking.

For OpenAI Realtime, the audio path is browser↔OpenAI; the backend doesn't
own the conversation lifecycle. What we DO need to enforce:

  1. Concurrent-session limit per user (prevents cost runaway from one user
     opening many tabs).
  2. Global concurrent ceiling (hard cap on simultaneous OpenAI sessions
     across the whole instance — protects the OpenAI bill from a spike).
  3. Daily-minute cap per user (rolls over at UTC midnight).

All three are atomic Redis operations. Falls back to permissive on Redis
errors so a Redis blip doesn't lock everyone out — log + alert instead.
"""

import json
import uuid
from datetime import datetime, timezone

from app.config import get_settings
from app.exceptions import SessionError
from app.logger import get_logger
from app.memory.redis_client import get_redis

logger = get_logger(__name__)

# Redis key prefixes — keep them short; Redis stores the key per entry.
_SESSION_KEY = "rt:session:{sid}"
_USER_SLOTS = "rt:slots:user:{uid}"
_GLOBAL_SLOTS = "rt:slots:global"
_USER_DAILY_MINUTES = "rt:minutes:{uid}:{date}"

# Session metadata TTL — long enough for the longest realtime call we'd allow
# (1 hour) plus slack. Slot counters expire faster (see acquire methods).
_SESSION_TTL_SECONDS = 3600


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class SessionManager:
    """Tracks realtime session concurrency and per-user daily usage."""

    def __init__(self) -> None:
        self._settings = get_settings()

    # ── Session lifecycle ───────────────────────────────────────────────────

    async def create_session(self, user_id: str) -> dict:
        """
        Allocate a new session record. Caller must already have acquired
        slots via try_acquire_slots(); this just persists metadata.
        """
        session_id = str(uuid.uuid4())
        now_iso = datetime.now(timezone.utc).isoformat()
        record = {
            "id": session_id,
            "user_id": user_id,
            "created_at": now_iso,
            "ended_at": None,
            "minutes_used": 0.0,
        }
        redis = await get_redis()
        await redis.setex(
            _SESSION_KEY.format(sid=session_id),
            _SESSION_TTL_SECONDS,
            json.dumps(record),
        )
        logger.info("realtime_session_created", session_id=session_id, user_id=user_id)
        return record

    async def get_session(self, session_id: str) -> dict:
        redis = await get_redis()
        raw = await redis.get(_SESSION_KEY.format(sid=session_id))
        if raw is None:
            raise SessionError(
                message=f"Session {session_id} not found or expired",
                details={"session_id": session_id},
            )
        return json.loads(raw)

    async def end_session(self, session_id: str, minutes_used: float) -> None:
        """
        Mark session ended, release slots, increment user's daily minute counter.

        Best-effort: if any individual Redis op fails we log and continue —
        a leaked slot recovers via TTL expiry; a missed minute tally is
        less bad than blocking the cleanup path.
        """
        try:
            session = await self.get_session(session_id)
        except SessionError:
            logger.warning("end_session_unknown_id", session_id=session_id)
            return

        user_id = session["user_id"]
        redis = await get_redis()

        # Decrement slot counters atomically. Floor at 0 to defend against
        # double-end calls that would otherwise drift negative.
        async with redis.pipeline() as pipe:
            await pipe.decr(_USER_SLOTS.format(uid=user_id))
            await pipe.decr(_GLOBAL_SLOTS)
            results = await pipe.execute()

        for key, val in zip(
            (_USER_SLOTS.format(uid=user_id), _GLOBAL_SLOTS), results
        ):
            if isinstance(val, int) and val < 0:
                await redis.set(key, 0)

        # Bump daily minute counter (rolls at UTC midnight via key TTL of 26h).
        if minutes_used > 0:
            day_key = _USER_DAILY_MINUTES.format(uid=user_id, date=_today_utc())
            try:
                async with redis.pipeline() as pipe:
                    await pipe.incrbyfloat(day_key, minutes_used)
                    await pipe.expire(day_key, 26 * 3600)
                    await pipe.execute()
            except Exception as exc:
                logger.warning(
                    "daily_minutes_increment_failed",
                    user_id=user_id,
                    minutes=minutes_used,
                    error=str(exc),
                )

        # Update session record (best-effort)
        session["ended_at"] = datetime.now(timezone.utc).isoformat()
        session["minutes_used"] = round(minutes_used, 3)
        try:
            await redis.setex(
                _SESSION_KEY.format(sid=session_id),
                _SESSION_TTL_SECONDS,
                json.dumps(session),
            )
        except Exception:
            pass

        logger.info(
            "realtime_session_ended",
            session_id=session_id,
            user_id=user_id,
            minutes_used=round(minutes_used, 3),
        )

    # ── Concurrency + cost gates ────────────────────────────────────────────

    async def release_slots(self, user_id: str) -> None:
        """
        Decrement both per-user and global slot counters atomically.

        Used when slots are reserved but a session record was never
        created (e.g. OpenAI mint failed). Floors at 0 to defend against
        double-release calls drifting negative.
        """
        redis = await get_redis()
        try:
            async with redis.pipeline() as pipe:
                await pipe.decr(_USER_SLOTS.format(uid=user_id))
                await pipe.decr(_GLOBAL_SLOTS)
                results = await pipe.execute()
            for key, val in zip(
                (_USER_SLOTS.format(uid=user_id), _GLOBAL_SLOTS), results
            ):
                if isinstance(val, int) and val < 0:
                    await redis.set(key, 0)
        except Exception as exc:
            logger.warning("release_slots_failed", user_id=user_id, error=str(exc))

    async def try_acquire_slots(self, user_id: str) -> tuple[bool, str | None]:
        """
        Atomically check + reserve a per-user slot AND a global slot.

        Returns (ok, reason). On failure, both slots are rolled back.
        Reason is a machine-readable code: "user_limit", "global_limit",
        "daily_cap", or "redis_error".
        """
        redis = await get_redis()

        # Daily-minute cap: fail fast before consuming any slot.
        try:
            day_key = _USER_DAILY_MINUTES.format(uid=user_id, date=_today_utc())
            raw_minutes = await redis.get(day_key)
            used = float(raw_minutes) if raw_minutes else 0.0
            if used >= self._settings.daily_minute_cap_per_user:
                logger.info(
                    "daily_cap_hit",
                    user_id=user_id,
                    minutes_used=round(used, 2),
                    cap=self._settings.daily_minute_cap_per_user,
                )
                return False, "daily_cap"
        except Exception as exc:
            logger.warning("daily_cap_check_failed_allowing", error=str(exc))

        # Per-user slot
        user_key = _USER_SLOTS.format(uid=user_id)
        try:
            user_count = await redis.incr(user_key)
            await redis.expire(user_key, _SESSION_TTL_SECONDS)
            if user_count > self._settings.max_concurrent_realtime_per_user:
                await redis.decr(user_key)
                return False, "user_limit"
        except Exception as exc:
            logger.error("user_slot_acquire_failed", error=str(exc))
            return False, "redis_error"

        # Global slot — only after user slot was reserved
        try:
            global_count = await redis.incr(_GLOBAL_SLOTS)
            await redis.expire(_GLOBAL_SLOTS, _SESSION_TTL_SECONDS)
            if global_count > self._settings.max_global_concurrent_realtime:
                # Roll back BOTH counters
                await redis.decr(_GLOBAL_SLOTS)
                await redis.decr(user_key)
                return False, "global_limit"
        except Exception as exc:
            logger.error("global_slot_acquire_failed", error=str(exc))
            await redis.decr(user_key)
            return False, "redis_error"

        logger.info(
            "realtime_slots_acquired",
            user_id=user_id,
            user_slot=user_count,
            global_slot=global_count,
        )
        return True, None

    async def get_user_daily_minutes(self, user_id: str) -> float:
        """Return minutes used today by this user. Used for UI display."""
        redis = await get_redis()
        try:
            raw = await redis.get(_USER_DAILY_MINUTES.format(uid=user_id, date=_today_utc()))
            return float(raw) if raw else 0.0
        except Exception:
            return 0.0
