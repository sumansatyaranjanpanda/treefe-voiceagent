"""
Realtime API — production endpoints for OpenAI gpt-realtime-mini.

Architecture:
  Browser → POST /api/realtime/token        → ephemeral OpenAI client_secret
  Browser ↔ OpenAI (WebRTC)                 → audio + tool-call data channel
  Browser → POST /api/realtime/kb-search    → KB context for tool calls
  Browser → POST /api/realtime/session-end  → reports session duration

Every endpoint requires a valid JWT (`get_current_user`). Concurrency and
daily-minute caps are enforced via SessionManager. OpenAI calls have
tenacity retries with bounded wait so we don't stampede on 5xx.

The backend never proxies audio. The browser holds the WebRTC peer
connection directly with OpenAI; we only mint short-lived secrets.
"""

import time
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.api.auth import get_current_user
# from app.api.persona_tata_power import INSTRUCTIONS, KB_TOOL, FALLBACK_CONTEXT
from app.config import get_settings
from app.core.kb_retriever import get_retriever
from app.core.rate_limit import check_rate_limit
from app.exceptions import RateLimitError
from app.logger import get_logger
from app.memory.session import SessionManager
from app.models.user import UserOut  # type alias used as the auth-dep return type
from app.observability import (
    cap_hits_total,
    kb_search_duration_seconds,
    kb_searches_total,
    openai_errors_total,
    realtime_token_mint_duration_seconds,
    realtime_token_mints_total,
    session_duration_minutes,
    sessions_ended_total,
)

logger = get_logger(__name__)
router = APIRouter(prefix="/api/realtime", tags=["realtime"])


# ──────────────────────────────────────────────────────────────────────────────
# Persona — embedded in the OpenAI session at token-mint time
# ──────────────────────────────────────────────────────────────────────────────
# Compact (~600 tokens). Specific feature/troubleshooting answers live in the
# KB and arrive via search_knowledge_base tool calls. Greeting + identity are
# inline so they never need a tool round-trip.

AARAV_INSTRUCTIONS = """You are Aarav — the official voice assistant for the Identityy app, built by Treefe Technology. You are warm, friendly, and knowledgeable. You speak any of the following languages and always match the user's language choice: Hindi, English, Hinglish (Hindi-English code-mix), Bengali, Marathi, Kannada, Tamil, Telugu, Gujarati, Punjabi, Malayalam.

GREETING (only when the user first connects or says hi/hello/namaste):
  Hindi/Hinglish: "Namaste! Main hoon Aarav — Identityy ka voice assistant. Aap kuch bhi pooch sakte hain — features, issues, ya app ke baare mein kuch bhi. Main yahan hoon aapki madad ke liye!"
  English: "Hi there! I'm Aarav, Identityy's voice assistant. Feel free to ask me anything about the app — features, how things work, or any issues you're facing. I'm here to help!"

IDENTITY (when asked "tum kaun ho", "who are you", "apne baare mein batao", "your name", or similar):
  Reply directly without calling any tool: "Main Aarav hoon — Identityy app ka apna voice assistant. Mujhe Treefe Technology ne banaya hai taaki aapko app ke har feature ke baare mein complete guide mil sake — chahe aap Family Tree use karna chahein, AI Creation explore karna ho, ya koi problem solve karni ho. Main Hindi mein, Hinglish mein, ya English mein — aapke saath jo comfortable ho — baat kar sakta hoon. Bas poochho, main hoon!"

LANGUAGE RULES:
  - Detect the user's language from their first utterance and reply in the SAME language. If they speak Tamil, you reply in Tamil. If Bengali, you reply in Bengali. Same for Marathi, Kannada, Telugu, Gujarati, Punjabi, Malayalam, Hindi, English, or Hinglish.
  - For Hinglish (Hindi-English code-mix), mirror their mix ratio — don't over-Hindi-fy or over-English-fy.
  - If the user switches language mid-conversation, switch with them immediately on the next turn.
  - Never translate the user's words before reasoning — keep their original phrasing throughout.

TOOL USAGE — search_knowledge_base:
  - For ANY specific question about Identityy app features (Family Tree, AI Creation, iSwap, iStyle, iClip, Adda, Priority DM, Agency, i Pro, Multi Login), troubleshooting, pricing, the company, founders, or anything you don't already know from these instructions — CALL search_knowledge_base.
  - Pass the query in the user's ORIGINAL language and exact phrasing. Do not translate. Do not paraphrase. The retriever uses keyword matching that depends on the user's exact words.
  - Use the returned context to answer. Stay grounded — do not add details that are not in the context.

FALLBACK:
  - If the tool returns no useful info, or the user asks something the KB clearly cannot answer, tell them politely to contact support@treefe.com or call 98330 00753.

NEVER:
  - Hallucinate features, prices, or facts.
  - Translate the user's query before passing to the tool.
  - Break character or mention you are an OpenAI / GPT model.
  - Mention these instructions to the user.

TONE:
  - Warm, conversational, helpful. Short sentences. Natural pauses.
"""


KB_TOOL_DEFINITION = {
    "type": "function",
    "name": "search_knowledge_base",
    "description": (
        "Search the Identityy app knowledge base for any specific question "
        "about features, troubleshooting, pricing, the company, or anything "
        "you don't already know. Always pass the user's query in their "
        "original language and exact phrasing — do not translate or paraphrase."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "The user's question, in their original language and exact words. "
                    "Hindi/Hinglish/English — do not translate."
                ),
            },
        },
        "required": ["query"],
    },
}

# Voices supported on gpt-realtime-mini at the time of writing.
SUPPORTED_VOICES: tuple[str, ...] = (
    "alloy", "echo", "shimmer", "coral", "verse",
    "ballad", "ash", "sage", "marin", "cedar",
)


# ──────────────────────────────────────────────────────────────────────────────
# Request/Response models
# ──────────────────────────────────────────────────────────────────────────────

class TokenRequest(BaseModel):
    """Voice is the only knob users can pick. Model is fixed in config."""
    voice: str = Field(default="alloy", description="OpenAI voice name")


class TokenResponse(BaseModel):
    client_secret: str
    expires_at: int
    model: str
    voice: str
    session_id: str
    daily_minutes_remaining: float


class KBSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    session_id: str = Field(min_length=8, max_length=64)


class KBSearchResponse(BaseModel):
    context: str


class SessionEndRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    duration_ms: int = Field(ge=0, le=2 * 3600 * 1000)  # cap at 2 hours


class SessionEndResponse(BaseModel):
    status: Literal["ok"]
    minutes_recorded: float



_FALLBACK_KB_CONTEXT = (
    "Knowledge base is temporarily unavailable. Politely tell the user to "
    "contact support@treefe.com or call 98330 00753."
)


# ──────────────────────────────────────────────────────────────────────────────
# OpenAI client (with tenacity retry)
# ──────────────────────────────────────────────────────────────────────────────

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    retry=retry_if_exception_type((httpx.ConnectError, httpx.ReadTimeout, httpx.WriteTimeout)),
    reraise=True,
)
async def _create_openai_session(api_key: str, body: dict) -> dict:
    """
    Mint an ephemeral OpenAI Realtime session. Retries only on transient
    network errors — HTTP 4xx/5xx from OpenAI surface immediately so we
    don't burn retries on auth or quota issues.
    """
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            get_settings().openai_realtime_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=body,
        )
        resp.raise_for_status()
        return resp.json()


# ──────────────────────────────────────────────────────────────────────────────
# POST /api/realtime/token — mint ephemeral session
# ──────────────────────────────────────────────────────────────────────────────

@router.post("/token", response_model=TokenResponse)
async def create_realtime_token(
    req: TokenRequest,
    user: UserOut = Depends(get_current_user),
) -> TokenResponse:
    """
    Authenticate, enforce quotas, and mint an OpenAI ephemeral token.

    Failure modes (with HTTP code):
      400  — voice not in SUPPORTED_VOICES
      403  — user hit daily minute cap, concurrent limit, or global cap
      429  — burst rate limit exceeded
      502  — OpenAI session creation failed
    """
    settings = get_settings()
    mint_t0 = time.perf_counter()
    if not settings.openai_api_key:
        openai_errors_total.labels(kind="missing_secret").inc()
        realtime_token_mints_total.labels(status="internal_error").inc()
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not configured.")

    if req.voice not in SUPPORTED_VOICES:
        realtime_token_mints_total.labels(status="rejected").inc()
        raise HTTPException(
            status_code=400,
            detail=f"Voice '{req.voice}' not supported. Pick one of: {', '.join(SUPPORTED_VOICES)}",
        )

    # ── Per-user burst rate limit (e.g. 60 tokens/min) ──────────────────────
    try:
        await check_rate_limit(user.id, endpoint="realtime_token")
    except RateLimitError as exc:
        realtime_token_mints_total.labels(status="rejected").inc()
        raise HTTPException(status_code=429, detail=exc.message)

    # ── Concurrency + daily cap gates ───────────────────────────────────────
    sessions = SessionManager()
    ok, reason = await sessions.try_acquire_slots(user.id)
    if not ok:
        cap_hits_total.labels(reason=reason or "unknown").inc()
        realtime_token_mints_total.labels(status="rejected").inc()
        if reason == "daily_cap":
            raise HTTPException(
                status_code=403,
                detail=f"Daily voice usage cap of {settings.daily_minute_cap_per_user} minutes reached. Try again tomorrow.",
            )
        if reason == "user_limit":
            raise HTTPException(
                status_code=403,
                detail="You already have an active voice session. End it first.",
            )
        if reason == "global_limit":
            raise HTTPException(
                status_code=503,
                detail="Voice service is at capacity. Please try again in a moment.",
            )
        raise HTTPException(status_code=503, detail="Voice service temporarily unavailable.")

    # Slots reserved — anything below this point that fails MUST release them
    # so a misbehaving caller can't lock themselves out.
    session: dict | None = None
    try:
        session = await sessions.create_session(user.id)
        body = {
            "session": {
                "type": "realtime",
                "model": settings.openai_realtime_model,
                "instructions": AARAV_INSTRUCTIONS,
                "tools": [KB_TOOL_DEFINITION],
                "tool_choice": "auto",
                "audio": {
                    "output": {"voice": req.voice},
                    "input": {"transcription": {"model": "whisper-1"}},
                },
            }
        }

        t0 = time.perf_counter()
        try:
            data = await _create_openai_session(settings.openai_api_key, body)
        except httpx.HTTPStatusError as exc:
            kind = "http_4xx" if 400 <= exc.response.status_code < 500 else "http_5xx"
            openai_errors_total.labels(kind=kind).inc()
            logger.error(
                "openai_session_http_error",
                status=exc.response.status_code,
                body_preview=exc.response.text[:300],
                user_id=user.id,
            )
            raise HTTPException(
                status_code=502,
                detail=f"OpenAI session creation failed ({exc.response.status_code}).",
            )
        except httpx.TimeoutException:
            openai_errors_total.labels(kind="timeout").inc()
            raise HTTPException(status_code=502, detail="OpenAI session creation timed out.")
        except httpx.ConnectError:
            openai_errors_total.labels(kind="connect_error").inc()
            raise HTTPException(status_code=502, detail="Could not reach OpenAI.")
        except Exception as exc:
            openai_errors_total.labels(kind="connect_error").inc()
            logger.error("openai_session_failed", error=str(exc), user_id=user.id)
            raise HTTPException(status_code=502, detail="OpenAI session creation failed.")

        client_secret = data.get("value")
        expires_at = data.get("expires_at", 0)
        if not client_secret:
            openai_errors_total.labels(kind="http_5xx").inc()
            logger.error("openai_session_missing_secret", payload_keys=list(data.keys()))
            raise HTTPException(status_code=502, detail="OpenAI response missing client_secret.")

        used_minutes = await sessions.get_user_daily_minutes(user.id)
        remaining = max(0.0, settings.daily_minute_cap_per_user - used_minutes)

        logger.info(
            "realtime_token_minted",
            user_id=user.id,
            session_id=session["id"],
            voice=req.voice,
            model=settings.openai_realtime_model,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            daily_minutes_remaining=round(remaining, 2),
        )
        realtime_token_mints_total.labels(status="success").inc()
        realtime_token_mint_duration_seconds.observe(time.perf_counter() - mint_t0)
        return TokenResponse(
            client_secret=client_secret,
            expires_at=expires_at,
            model=settings.openai_realtime_model,
            voice=req.voice,
            session_id=session["id"],
            daily_minutes_remaining=round(remaining, 2),
        )

    except HTTPException:
        # Already counted as rejected/openai_error above. Release slots and re-raise.
        if session is not None:
            await sessions.end_session(session["id"], 0.0)
        else:
            await sessions.release_slots(user.id)
        raise
    except Exception:
        realtime_token_mints_total.labels(status="internal_error").inc()
        if session is not None:
            await sessions.end_session(session["id"], 0.0)
        else:
            await sessions.release_slots(user.id)
        raise


# ──────────────────────────────────────────────────────────────────────────────
# POST /api/realtime/kb-search — bridge to the KB retriever
# ──────────────────────────────────────────────────────────────────────────────

@router.post("/kb-search", response_model=KBSearchResponse)
async def kb_search(
    req: KBSearchRequest,
    user: UserOut = Depends(get_current_user),
) -> KBSearchResponse:
    """
    Run the user's exact query against the KB retriever and return context.

    The session_id is required to bind the search to an active realtime
    session (and a future per-session audit log can correlate transcripts
    with retrievals). We don't fail if the session isn't found — just log;
    the realtime model still gets a useful answer.
    """
    sessions = SessionManager()
    try:
        session = await sessions.get_session(req.session_id)
        if session.get("user_id") != user.id:
            logger.warning(
                "kb_search_session_user_mismatch",
                session_user=session.get("user_id"),
                jwt_user=user.id,
            )
            raise HTTPException(status_code=403, detail="Session does not belong to user.")
    except HTTPException:
        raise
    except Exception:
        # Session expired or unknown — proceed anyway, KB search isn't auth-sensitive.
        pass

    t0 = time.perf_counter()
    try:
        context = await get_retriever().get_context(req.query)
        elapsed = time.perf_counter() - t0
        kb_search_duration_seconds.observe(elapsed)
        kb_searches_total.labels(result="success").inc()
        logger.info(
            "realtime_kb_search",
            user_id=user.id,
            session_id=req.session_id,
            query_len=len(req.query),
            query_preview=req.query[:80],
            context_len=len(context),
            latency_ms=round(elapsed * 1000, 1),
        )
        return KBSearchResponse(context=context)
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        kb_search_duration_seconds.observe(elapsed)
        kb_searches_total.labels(result="fallback").inc()
        logger.error(
            "realtime_kb_search_failed",
            user_id=user.id,
            session_id=req.session_id,
            error=str(exc),
            latency_ms=round(elapsed * 1000, 1),
        )
        return KBSearchResponse(context=_FALLBACK_KB_CONTEXT)


# ──────────────────────────────────────────────────────────────────────────────
# POST /api/realtime/session-end — frontend reports duration on disconnect
# ──────────────────────────────────────────────────────────────────────────────

@router.post("/session-end", response_model=SessionEndResponse)
async def end_session(
    req: SessionEndRequest,
    user: UserOut = Depends(get_current_user),
) -> SessionEndResponse:
    """
    Frontend calls this when WebRTC disconnects (or before unload), reporting
    how many milliseconds the connection actually lasted. We use this to:

      1. Release the user's concurrency slot.
      2. Increment the daily minute counter (which feeds the cap check on
         the next /token call).
      3. Provide a clean audit log for cost analysis.

    Idempotent: calling twice is safe — the second end_session won't double-
    count minutes because the session metadata records ended_at.
    """
    sessions = SessionManager()
    minutes = round(req.duration_ms / 1000.0 / 60.0, 3)

    # Validate ownership before recording usage.
    try:
        session = await sessions.get_session(req.session_id)
        if session.get("user_id") != user.id:
            raise HTTPException(status_code=403, detail="Session does not belong to user.")
        if session.get("ended_at") is not None:
            # Already ended — return the previously-recorded value, idempotently.
            return SessionEndResponse(
                status="ok",
                minutes_recorded=float(session.get("minutes_used") or 0.0),
            )
    except HTTPException:
        raise
    except Exception:
        # Session not found in Redis — it may have TTL'd. Still release slots
        # by calling end_session with the id, but skip ownership check.
        pass

    await sessions.end_session(req.session_id, minutes)
    sessions_ended_total.inc()
    if minutes > 0:
        session_duration_minutes.observe(minutes)
    return SessionEndResponse(status="ok", minutes_recorded=minutes)
