"""
WebSocket Voice Endpoint — `/ws/voice?token=<jwt>`

This is the real-time pipeline:
  Client audio → VAD → STT → LLM → TTS → Client audio

Connection lifecycle:
  1. Verify JWT before accepting (close 4001 if invalid)
  2. Check concurrent WS slot (close 4029 if limit hit)
  3. Accept → create session + VAD + InterruptManager → send session_ready
  4. Audio loop: process binary chunks through VAD, JSON control messages inline
  5. finally: always end_session + release_ws_slot (even on crash)
"""

import asyncio
import base64
import json
import time
import uuid
from typing import Any, Awaitable, Callable

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from jose import JWTError, jwt

from app.config import get_settings
from app.core.interrupt import InterruptManager
from app.core.agent import get_agent_runner
from app.core.rate_limit import check_rate_limit
from app.core.stt import get_stt_client
from app.core.tts import get_tts_client
from app.core.vad import SessionVAD
from app.exceptions import LLMError, RateLimitError, STTError, TTSError
from app.logger import get_logger
from app.memory.session import SessionManager

logger = get_logger(__name__)
router = APIRouter(tags=["voice"])

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _verify_token(token: str) -> str | None:
    """
    Decode a JWT access token and return the user_id (sub claim).
    Returns None if the token is invalid or expired.
    """
    settings = get_settings()
    try:
        payload = jwt.decode(
            token, settings.jwt_secret, algorithms=[settings.jwt_algorithm]
        )
        if payload.get("type") != "access":
            return None
        return payload.get("sub")
    except JWTError:
        return None


async def _send(ws: WebSocket, msg: dict, lock: asyncio.Lock | None = None) -> None:
    """Send a JSON message to the client, ignoring closed-connection errors."""
    try:
        if lock is None:
            await ws.send_text(json.dumps(msg))
        else:
            async with lock:
                await ws.send_text(json.dumps(msg))
    except Exception:
        pass


# ──────────────────────────────────────────────────────────────────────────────
# Response pipeline task (cancellable)
# ──────────────────────────────────────────────────────────────────────────────

async def _run_response_pipeline(
    transcript: str,
    language_code: str,
    session_id: str,
    history: list[dict],
    turn_id: str,
    send: Callable[[dict], Awaitable[None]],
) -> str:
    """
    Full LLM→TTS pipeline for a single turn.
    This runs as an asyncio.Task so it can be cancelled on interrupt.

    Steps:
      1. Stream LLM tokens
      2. Pipe tokens through TTS sentence streaming
      3. Send each audio_chunk (base64) to client
      4. Send audio_done when finished

    `send` is a per-turn callable that the WS handler builds; it drops
    messages once this turn is no longer the active one (gen-gated). That
    way a cancelled-but-not-yet-dead task can't leak audio to the client.
    """
    from app.models.messages import ServerMessageType

    tts_client = get_tts_client()
    agent_runner = get_agent_runner()

    pipeline_t0 = time.perf_counter()
    llm_first_token_ms: float | None = None
    tts_first_audio_ms: float | None = None

    try:
        # Token generator from LangGraph Agent
        token_gen = agent_runner.stream_response(
            transcript=transcript,
            history=history,
            language_code=language_code,
            session_id=session_id,
        )

        # Collect full response text for history + send tokens to client
        full_response_tokens: list[str] = []

        async def _collecting_gen():
            nonlocal llm_first_token_ms
            async for tok in token_gen:
                if llm_first_token_ms is None:
                    llm_first_token_ms = round(
                        (time.perf_counter() - pipeline_t0) * 1000, 1
                    )
                full_response_tokens.append(tok)
                await send({
                    "type": ServerMessageType.LLM_CHUNK,
                    "turn_id": turn_id,
                    "text": tok,
                })
                yield tok

        # Stream TTS chunks
        async for audio_bytes in tts_client.stream_from_text(
            _collecting_gen(), language_code, session_id
        ):
            if not audio_bytes:
                continue
            if tts_first_audio_ms is None:
                tts_first_audio_ms = round(
                    (time.perf_counter() - pipeline_t0) * 1000, 1
                )
                logger.info(
                    "pipeline_timing",
                    session_id=session_id,
                    llm_first_token_ms=llm_first_token_ms,
                    tts_first_audio_ms=tts_first_audio_ms,
                )
            await send({
                "type": ServerMessageType.TTS_CHUNK,
                "turn_id": turn_id,
                "audio_b64": base64.b64encode(audio_bytes).decode("ascii"),
            })

        await send({
            "type": ServerMessageType.AUDIO_DONE,
            "turn_id": turn_id,
        })

        return "".join(full_response_tokens)

    except asyncio.CancelledError:
        # Clean interrupt — send audio_done so client knows to stop.
        # The gated send will drop this if a newer turn has already started.
        await send({
            "type": ServerMessageType.AUDIO_DONE,
            "turn_id": turn_id,
            "cancelled": True,
        })
        raise


# ──────────────────────────────────────────────────────────────────────────────
# WebSocket Endpoint
# ──────────────────────────────────────────────────────────────────────────────

@router.websocket("/ws/voice")
async def voice_websocket(ws: WebSocket, token: str = "") -> None:
    """
    Real-time voice WebSocket endpoint.

    Query param:
        token: JWT access token (required)

    Close codes:
        4001 — invalid/missing JWT
        4029 — concurrent connection limit reached
    """
    from app.models.messages import ClientMessageType, ServerMessageType

    settings = get_settings()
    session_mgr = SessionManager()
    session_id: str | None = None
    user_id: str | None = None

    # ── 1. Verify JWT BEFORE accepting ──────────────────────────────────────
    user_id = _verify_token(token)
    if not user_id:
        await ws.close(code=4001, reason="Invalid or missing token")
        logger.warning("ws_rejected_invalid_token")
        return

    # ── 1b. Rate limit: WS connect ───────────────────────────────────────────
    try:
        await check_rate_limit(user_id, endpoint="ws_connect")
    except RateLimitError:
        await ws.close(code=4029, reason="Connection rate limit exceeded")
        return

    # ── 2. Check concurrent WS slot ─────────────────────────────────────────
    slot_acquired = await session_mgr.acquire_ws_slot(user_id)
    if not slot_acquired:
        await ws.close(code=4029, reason="Too many concurrent connections")
        return

    vad: SessionVAD | None = None
    interrupt_mgr: InterruptManager | None = None
    send_lock = asyncio.Lock()

    try:
        # ── 3. Accept connection ─────────────────────────────────────────────
        await ws.accept()

        # Create session
        session = await session_mgr.create_session(user_id)
        session_id = session["id"]
        language_code = session["language"]

        # Init VAD and interrupt manager
        vad = SessionVAD()
        interrupt_mgr = InterruptManager(session_id)

        # Send session_ready
        await _send(ws, {
            "type": ServerMessageType.SESSION_READY,
            "session_id": session_id,
            "language": language_code,
        }, send_lock)

        logger.info(
            "ws_connected",
            session_id=session_id,
            user_id=user_id,
        )

        e2e_start: float | None = None
        active_response_task: asyncio.Task | None = None
        active_turn_id: str | None = None

        async def cancel_active_response(reason: str, reset_vad: bool = False) -> bool:
            """
            Cancel the in-flight assistant response without closing the session.

            The receive loop keeps running, so after cancellation the next audio
            chunks are processed as a fresh user query.

            Two guarantees:
              1. active_turn_id is cleared FIRST — this immediately mutes the
                 in-flight task's gated_send wrapper, so no more tts/llm chunks
                 from the cancelled turn can leak to the client.
              2. We await the cancelled task (with timeout) so the next pipeline
                 doesn't race with a still-running TTS HTTP call from the old turn.
            """
            nonlocal active_response_task, active_turn_id

            if not interrupt_mgr or not interrupt_mgr.is_busy():
                return False

            cancelled_turn_id = active_turn_id
            active_response_task = None
            active_turn_id = None  # gated_send instantly mutes the old task

            # Send INTERRUPTED to frontend so it flushes the audio player.
            await _send(ws, {
                "type": ServerMessageType.INTERRUPTED,
                "turn_id": cancelled_turn_id,
                "reason": reason,
            }, send_lock)

            # Cancel the pipeline task and wait briefly for it to actually finish.
            # 0.5s is enough for an in-flight Sarvam HTTP request to abort; if it
            # genuinely hangs, gated_send already prevents leaks past this point.
            await interrupt_mgr.interrupt_and_wait(timeout=0.5)

            if reset_vad and vad:
                vad.reset()

            return True

        def launch_response_task(
            transcript_text: str,
            response_language: str,
            response_history: list[dict],
            stt_ms: float,
            turn_e2e_start: float | None,
        ) -> None:
            """
            Start the assistant pipeline in the background.

            This intentionally does not await the task. The WebSocket receive
            loop must remain free to hear barge-in audio/control messages.
            """
            nonlocal active_response_task, active_turn_id

            turn_id = str(uuid.uuid4())
            active_turn_id = turn_id
            pipeline_start = time.perf_counter()

            # Per-turn gated send: the moment cancel_active_response or a newer
            # turn moves active_turn_id off this turn, every send becomes a no-op.
            # This is the source-side guard that makes "agent keeps talking after
            # interrupt" impossible — even if the task hasn't received its
            # CancelledError yet, its outgoing chunks die here.
            async def gated_send(msg: dict) -> None:
                if active_turn_id != turn_id:
                    return
                await _send(ws, msg, send_lock)

            async def _runner() -> None:
                nonlocal active_response_task, active_turn_id
                assistant_text: str | None = None
                try:
                    assistant_text = await _run_response_pipeline(
                        transcript_text,
                        response_language,
                        session_id,
                        response_history,
                        turn_id,
                        gated_send,
                    )

                    pipeline_ms = round(
                        (time.perf_counter() - pipeline_start) * 1000, 1
                    )
                    if turn_e2e_start is not None:
                        e2e_ms = round(
                            (time.perf_counter() - turn_e2e_start) * 1000, 1
                        )
                        logger.info(
                            "turn_complete",
                            session_id=session_id,
                            turn_id=turn_id,
                            stt_ms=stt_ms,
                            llm_tts_ms=pipeline_ms,
                            history_turns=len(response_history),
                            e2e_ms=e2e_ms,
                            response_word_count=len(assistant_text.split()),
                            language=response_language,
                        )

                    if assistant_text:
                        await session_mgr.add_turn(
                            session_id,
                            "assistant",
                            assistant_text,
                            response_language,
                        )

                except asyncio.CancelledError:
                    logger.info(
                        "response_pipeline_cancelled",
                        session_id=session_id,
                        turn_id=turn_id,
                    )
                except LLMError as exc:
                    logger.error(
                        "turn_llm_failed",
                        session_id=session_id,
                        turn_id=turn_id,
                        error=exc.message,
                    )
                    await _send(ws, {
                        "type": ServerMessageType.ERROR,
                        "code": exc.code,
                        "error": "I'm having trouble thinking right now. Please try again.",
                        "turn_id": turn_id,
                    }, send_lock)
                except TTSError as exc:
                    logger.error(
                        "turn_tts_failed",
                        session_id=session_id,
                        turn_id=turn_id,
                        error=exc.message,
                    )
                    await _send(ws, {
                        "type": ServerMessageType.ERROR,
                        "code": exc.code,
                        "error": exc.message,
                        "turn_id": turn_id,
                    }, send_lock)
                except Exception as exc:
                    logger.error(
                        "turn_unexpected_error",
                        session_id=session_id,
                        turn_id=turn_id,
                        error=str(exc),
                        error_type=type(exc).__name__,
                    )
                    await _send(ws, {
                        "type": ServerMessageType.ERROR,
                        "code": "INTERNAL_ERROR",
                        "error": "An unexpected error occurred.",
                        "turn_id": turn_id,
                    }, send_lock)
                finally:
                    if active_turn_id == turn_id:
                        active_response_task = None
                        active_turn_id = None

            active_response_task = asyncio.create_task(_runner())
            interrupt_mgr.register_tasks(active_response_task)

        # ── 4. Main audio loop ───────────────────────────────────────────────
        while True:
            try:
                message = await ws.receive()
            except WebSocketDisconnect:
                break

            # WebSocket disconnect signal from FastAPI
            if message["type"] == "websocket.disconnect":
                break

            # Determine raw bytes payload
            if "bytes" in message and message["bytes"] is not None:
                raw_bytes = message["bytes"]
            elif "text" in message and message["text"] is not None:
                raw_bytes = message["text"].encode("utf-8")
            else:
                continue

            # Try to parse as JSON control message first
            try:
                msg: dict[str, Any] = json.loads(raw_bytes.decode("utf-8"))
                msg_type = msg.get("type")

                if msg_type == ClientMessageType.INTERRUPT:
                    await cancel_active_response(
                        reason="client_interrupt",
                        reset_vad=True,
                    )

                elif msg_type == ClientMessageType.END_SESSION:
                    break

                continue  # handled as JSON

            except (json.JSONDecodeError, UnicodeDecodeError):
                pass  # binary audio chunk — fall through

            # ── Binary audio chunk → VAD ─────────────────────────────────────
            try:
                vad_result = await vad.process_chunk(raw_bytes)
            except Exception as exc:
                logger.error(
                    "vad_error", session_id=session_id, error=str(exc)
                )
                continue

            event = vad_result.get("event")

            if event == "speech_start":
                e2e_start = time.perf_counter()
                # If already generating → interrupt
                await cancel_active_response(
                    reason="speech_start",
                    reset_vad=False,
                )

            elif event == "speech_end":
                buffered_audio = vad_result.get("buffered_audio", b"")
                if not buffered_audio:
                    continue

                stt_start = time.perf_counter()

                # ── Per-turn error boundary ──────────────────────────────────
                try:
                    # If a prior response somehow survived until utterance end,
                    # cancel it before starting this new turn.
                    await cancel_active_response(
                        reason="new_user_turn",
                        reset_vad=False,
                    )

                    # STT
                    stt_client = get_stt_client()
                    stt_result = await stt_client.transcribe(
                        buffered_audio, language_hint=language_code
                    )
                    stt_ms = round((time.perf_counter() - stt_start) * 1000, 1)

                    transcript_text = stt_result.text
                    detected_lang = stt_result.language_code

                    # Skip LLM/TTS if STT returned empty (silence / background noise)
                    if not transcript_text or not transcript_text.strip():
                        logger.info(
                            "stt_empty_skipping_turn",
                            session_id=session_id,
                            stt_ms=stt_ms,
                        )
                        e2e_start = None  # don't measure e2e for skipped turn
                        continue

                    # Update language if detected differently
                    if detected_lang and detected_lang != language_code:
                        language_code = detected_lang
                        await session_mgr.update_session(
                            session_id, {"language": language_code}
                        )
                        await _send(ws, {
                            "type": ServerMessageType.LANGUAGE_DETECTED,
                            "language": language_code,
                        }, send_lock)

                    # Send transcript (final STT chunk)
                    await _send(ws, {
                        "type": ServerMessageType.STT_CHUNK,
                        "text": transcript_text,
                        "is_final": True,
                        "language": detected_lang,
                    }, send_lock)

                    # Fetch history BEFORE adding the current turn so that:
                    # 1. The current question isn't duplicated (agent.py appends
                    #    HumanMessage(transcript) again at the end of all_messages).
                    # 2. Orphaned user turns left by interrupted responses are
                    #    stripped — they have no paired assistant reply and cause
                    #    malformed alternating-role sequences that confuse the LLM.
                    HISTORY_TURN_CAP = 3
                    history = await session_mgr.get_history(session_id)
                    if len(history) > HISTORY_TURN_CAP * 2:
                        history = history[-HISTORY_TURN_CAP * 2:]
                    while history and history[-1].get("role") == "user":
                        history = history[:-1]

                    # Save user turn to history (after fetching, not before)
                    await session_mgr.add_turn(
                        session_id, "user", transcript_text, detected_lang,
                        latency_ms=stt_ms,
                    )

                    # Send thinking indicator
                    await _send(ws, {"type": ServerMessageType.THINKING}, send_lock)

                    launch_response_task(
                        transcript_text=transcript_text,
                        response_language=language_code,
                        response_history=history,
                        stt_ms=stt_ms,
                        turn_e2e_start=e2e_start,
                    )
                    e2e_start = None

                except STTError as exc:
                    logger.error(
                        "turn_stt_failed",
                        session_id=session_id,
                        error=exc.message,
                    )
                    await _send(ws, {
                        "type": ServerMessageType.ERROR,
                        "code": exc.code,
                        "error": exc.message,
                    }, send_lock)
                    # Continue listening — don't crash session

                except LLMError as exc:
                    logger.error(
                        "turn_llm_failed",
                        session_id=session_id,
                        error=exc.message,
                    )
                    await _send(ws, {
                        "type": ServerMessageType.ERROR,
                        "code": exc.code,
                        "error": "I'm having trouble thinking right now. Please try again.",
                    }, send_lock)

                except TTSError as exc:
                    logger.error(
                        "turn_tts_failed",
                        session_id=session_id,
                        error=exc.message,
                    )
                    await _send(ws, {
                        "type": ServerMessageType.ERROR,
                        "code": exc.code,
                        "error": exc.message,
                    }, send_lock)

                except Exception as exc:
                    logger.error(
                        "turn_unexpected_error",
                        session_id=session_id,
                        error=str(exc),
                        error_type=type(exc).__name__,
                    )
                    await _send(ws, {
                        "type": ServerMessageType.ERROR,
                        "code": "INTERNAL_ERROR",
                        "error": "An unexpected error occurred.",
                    }, send_lock)

    except WebSocketDisconnect:
        logger.info("ws_client_disconnected", session_id=session_id)

    except Exception as exc:
        logger.error(
            "ws_unexpected_error",
            session_id=session_id,
            error=str(exc),
            error_type=type(exc).__name__,
        )

    finally:
        # ── ALWAYS clean up ──────────────────────────────────────────────────
        if interrupt_mgr and interrupt_mgr.is_busy():
            await interrupt_mgr.interrupt()

        if session_id:
            try:
                # Get session data + history before deleting from Redis
                session_data = await session_mgr.get_session(session_id)
                history = await session_mgr.get_history(session_id)

                # Archive to PostgreSQL for analytics (non-fatal)
                from app.db.postgres import archive_session
                await archive_session(session_data, history)

            except Exception as exc:
                logger.error(
                    "session_archive_error",
                    session_id=session_id,
                    error=str(exc),
                )

            try:
                await session_mgr.end_session(session_id)
            except Exception as exc:
                logger.error(
                    "session_cleanup_error",
                    session_id=session_id,
                    error=str(exc),
                )

        if user_id:
            try:
                await session_mgr.release_ws_slot(user_id)
            except Exception as exc:
                logger.error(
                    "ws_slot_release_error",
                    user_id=user_id,
                    error=str(exc),
                )

        logger.info(
            "ws_closed",
            session_id=session_id,
            user_id=user_id,
        )
