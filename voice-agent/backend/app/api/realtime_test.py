"""
GPT-Realtime-2 Test Rig — `/api/realtime/*`

Isolated evaluation endpoints for OpenAI's gpt-realtime-2 voice model.
NOT part of the production voice pipeline (Sarvam → LangGraph → Sarvam).
Safe to delete entirely without touching anything else.

Two endpoints:
  POST /api/realtime/token      — mints an ephemeral OpenAI Realtime session
                                  with Aarav persona + search_knowledge_base tool
  POST /api/realtime/kb-search  — bridge that lets the realtime model call
                                  the existing KBRetriever (pgvector + BM25)

The browser opens a WebRTC connection directly to OpenAI's Realtime API
using the ephemeral token. When the model decides it needs the KB, it
emits a function call over the data channel; the frontend POSTs that
to /api/realtime/kb-search and feeds the result back to the model.

This rig reuses get_retriever() as-is — no changes to the production
RAG pipeline.
"""

import time

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.core.kb_retriever import get_retriever
from app.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/realtime", tags=["realtime-test"])


# ──────────────────────────────────────────────────────────────────────────────
# Persona — what makes the realtime model BE Aarav
# ──────────────────────────────────────────────────────────────────────────────
# This is intentionally compact (~600 tokens). Specific feature/troubleshoot
# answers live in the KB and come in via search_knowledge_base tool calls.
# Identity + greeting are baked in here so they never need a tool round-trip.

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
  - When unsure of a language, default to the user's most recent language.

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


# ──────────────────────────────────────────────────────────────────────────────
# /api/realtime/token — mint ephemeral session
# ──────────────────────────────────────────────────────────────────────────────

class TokenRequest(BaseModel):
    """Optional overrides for the test rig — all fields have safe defaults."""
    voice: str = "alloy"
    # Default to gpt-realtime-mini: OpenAI's launch notes call it
    # "particularly strong in Hindi, Bengali, Mandarin, Japanese, Indonesian"
    # — likely better for Aarav than the flagship gpt-realtime-2 at lower cost.
    model: str = "gpt-realtime-mini"


class TokenResponse(BaseModel):
    """The ephemeral client secret the browser uses for WebRTC auth."""
    client_secret: str
    expires_at: int
    model: str
    voice: str


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    reraise=True,
)
async def _create_openai_session(api_key: str, body: dict) -> dict:
    """
    Call OpenAI's Realtime sessions endpoint to mint an ephemeral token.

    Retries with exponential backoff on transient failures (network, 5xx).
    Lets HTTPStatusError propagate so the route can convert to a clean 502.
    """
    async with httpx.AsyncClient(timeout=15.0) as client:
        # GA endpoint — /v1/realtime/sessions is the older beta path and
        # rejects gpt-realtime-2 with "only available on the GA API".
        resp = await client.post(
            "https://api.openai.com/v1/realtime/client_secrets",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=body,
        )
        resp.raise_for_status()
        return resp.json()


@router.post("/token", response_model=TokenResponse)
async def create_realtime_token(req: TokenRequest) -> TokenResponse:
    """
    Mint an ephemeral OpenAI Realtime session token for browser WebRTC.

    The session is pre-configured with Aarav persona + search_knowledge_base
    tool. The browser uses the returned client_secret to open a WebRTC peer
    connection directly to OpenAI; our backend never proxies audio.
    """
    settings = get_settings()
    if not settings.openai_api_key:
        logger.error("realtime_token_no_api_key")
        raise HTTPException(
            status_code=500,
            detail="OPENAI_API_KEY not configured on the backend.",
        )

    # GA API body shape: everything nests under `session`, voice moved
    # under audio.output.voice, input transcription under audio.input.
    body = {
        "session": {
            "type": "realtime",
            "model": req.model,
            "instructions": AARAV_INSTRUCTIONS,
            "tools": [KB_TOOL_DEFINITION],
            "tool_choice": "auto",
            "audio": {
                "output": {"voice": req.voice},
                # Transcribe user speech so we can see exactly what the
                # model heard vs what it passed to the search tool.
                "input": {"transcription": {"model": "whisper-1"}},
            },
        }
    }

    t0 = time.perf_counter()
    try:
        data = await _create_openai_session(settings.openai_api_key, body)
    except httpx.HTTPStatusError as exc:
        logger.error(
            "realtime_token_openai_error",
            status=exc.response.status_code,
            body_preview=exc.response.text[:500],
        )
        raise HTTPException(
            status_code=502,
            detail=f"OpenAI session creation failed: {exc.response.status_code}",
        )
    except Exception as exc:
        logger.error("realtime_token_failed", error=str(exc))
        raise HTTPException(status_code=502, detail="OpenAI session creation failed.")

    # GA response shape: { value, expires_at, session }
    client_secret = data.get("value")
    expires_at = data.get("expires_at", 0)
    if not client_secret:
        logger.error("realtime_token_missing_client_secret", payload_keys=list(data.keys()))
        raise HTTPException(status_code=502, detail="OpenAI response missing client_secret.")

    logger.info(
        "realtime_token_minted",
        model=req.model,
        voice=req.voice,
        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
    )
    return TokenResponse(
        client_secret=client_secret,
        expires_at=expires_at,
        model=req.model,
        voice=req.voice,
    )


# ──────────────────────────────────────────────────────────────────────────────
# /api/realtime/kb-search — bridge to existing KBRetriever
# ──────────────────────────────────────────────────────────────────────────────

class KBSearchRequest(BaseModel):
    query: str


class KBSearchResponse(BaseModel):
    context: str


_FALLBACK_CONTEXT = (
    "Knowledge base unavailable right now. Politely tell the user to contact "
    "support@treefe.com or call 98330 00753."
)


@router.post("/kb-search", response_model=KBSearchResponse)
async def kb_search(req: KBSearchRequest) -> KBSearchResponse:
    """
    Bridge the realtime model's tool call to the existing KBRetriever.

    Logs the EXACT query passed by the model so we can detect translation
    drift (model paraphrasing user input before search). This is one of the
    main failure modes when swapping a custom prompt-based agent for a
    realtime model.
    """
    t0 = time.perf_counter()
    try:
        context = await get_retriever().get_context(req.query)
        logger.info(
            "realtime_kb_search",
            query=req.query,
            query_len=len(req.query),
            context_len=len(context),
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )
        return KBSearchResponse(context=context)
    except Exception as exc:
        logger.error(
            "realtime_kb_search_failed",
            query=req.query,
            error=str(exc),
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )
        return KBSearchResponse(context=_FALLBACK_CONTEXT)
