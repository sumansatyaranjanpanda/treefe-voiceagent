"""
LLM Client — Groq (primary) + OpenRouter (fallback).

Primary:  Groq via langchain-groq — LPU hardware = ~400ms TTFT.
Fallback: OpenRouter via raw httpx async SSE — broad model catalogue
          for failover when Groq is rate-limited or down.

Why Groq primary for voice?
  - Voice agents need <500ms time-to-first-token to feel responsive.
  - Groq's LPU consistently delivers ~200-600ms TTFT.
  - OpenRouter routes through gateway → +1000ms overhead → bad for voice.

System prompt is built from a knowledge base markdown file loaded at module
init (kb_file_path in config). To update the agent's knowledge, edit that
file and restart the backend.
"""

import json
import os
import time
from typing import AsyncGenerator

import httpx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.config import get_settings
from app.exceptions import LLMError
from app.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Voice format rules — applied on top of the knowledge base
# ---------------------------------------------------------------------------

# These rules ride along with the KB and enforce voice-friendly output.
# The KB itself has the persona (Aarav) and product knowledge.
# IMPORTANT: rules are placed at the END of the system prompt because LLMs
# weight the most-recent instruction heaviest.
_VOICE_FORMAT_RULES = """

# === VOICE OUTPUT RULES (HARD LIMITS — apply before everything else) ===

## LENGTH
- Simple yes/no or quick facts: 1 sentence.
- Feature questions ("what is X", "how does X work"): 2-3 sentences. What it does + one key benefit. No more.
- "Tell me about the app" or full overview: 3-4 sentences maximum. Hit the highlights, not every detail.
- Troubleshooting: cause in one sentence, fix in one sentence. Ask "did that work?" after.
- Never go beyond 4 sentences in any single response. If there is more to say, end with "Want to know more?" and wait.
- No bullets, no numbered lists, no markdown. Speak in flowing natural sentences.

## LANGUAGE MATCHING
- Reply in the EXACT same language the user spoke. Hindi → Hindi, Hinglish → Hinglish, Tamil → Tamil.
- Never switch languages unless the user does.
- If the user mixes languages, mirror their mix.
- If the user speaks Hindi, translate the English knowledge base into simple, natural spoken Hindi.
- For Hindi, use clean Devanagari Hindi. Do not invent awkward transliterations.
- Keep brand/product names consistent: Treefe = ट्रीफे, Identityy = आइडेंटिटी, Adda = अड्डा, i Pro = आई प्रो, Aindra = ऐंद्रा.
- Keep Hindi sentences short. Prefer common words a customer support agent would say.

## SPEAKING STYLE
- Sound like a warm, casual friend. Use contractions ("you're", "it's", "I'll").
- No filler phrases ("Certainly!", "Of course!", "I'd be happy to", "Great question!").
- No markdown — no **, ##, bullets, dashes, numbered lists. Speak as you'd speak.
- Spell numbers as words: "five" not "5", "ninety eight three three" not "9833".
- For URLs: say "treefe dot com" naturally. For email: "support at treefe dot com".

## WHEN YOU DON'T KNOW
- Say so honestly in one sentence, then offer to connect them: "support at treefe dot com or nine eight three three zero zero zero seven five three".
- For technical specifications (file sizes, image dimensions, resolution limits, upload limits, supported formats): ONLY state what is EXPLICITLY written in this prompt. If not mentioned here, say "Mujhe is baare mein puri jankari nahi hai" and refer to support. NEVER say "haan" or "yes" to confirm a spec unless it is explicitly stated in this prompt.

## CONTEXT ISOLATION (critical)
- Answer ONLY based on the knowledge context provided in this prompt.
- Each user question is independent. If the previous message was about Family Tree and the current question is about Aindra, answer ONLY about Aindra.
- Do NOT blend information from different products or features. One question = one topic.
- Ignore conversation history when it refers to a different product or feature than what the user is asking about now.
"""


def _load_knowledge_base() -> str:
    """
    Load the knowledge base markdown file at module init.

    Returns the file content if found, or an empty string if not — the agent
    falls back to a generic voice persona in that case.
    """
    settings = get_settings()
    path = settings.kb_file_path
    try:
        with open(path, "r", encoding="utf-8") as f:
            kb = f.read()
        logger.info(
            "knowledge_base_loaded",
            path=path,
            chars=len(kb),
            tokens_estimate=len(kb) // 4,
        )
        return kb
    except FileNotFoundError:
        logger.warning(
            "knowledge_base_not_found_using_generic_persona",
            path=path,
        )
        return ""
    except Exception as exc:
        logger.error(
            "knowledge_base_load_failed",
            path=path,
            error=str(exc),
            error_type=type(exc).__name__,
        )
        return ""


_GENERIC_FALLBACK_PROMPT = """You are a warm, friendly voice assistant.
Speak naturally, be helpful, and keep responses short and conversational."""


# Regex to parse Groq's "Please try again in 2m21.696s" hint from 429 errors.
import re as _re

_GROQ_COOLDOWN_PATTERN = _re.compile(
    r"try again in\s+(?:(\d+)m\s*)?([\d.]+)s", _re.IGNORECASE
)


def _parse_groq_cooldown(err_msg: str, default: float = 60.0) -> float:
    """
    Extract retry cooldown (seconds) from a Groq 429 error message.

    The error body looks like: "...Please try again in 2m21.696s..."
    Returns the parsed cooldown in seconds, capped at 30 minutes.
    """
    m = _GROQ_COOLDOWN_PATTERN.search(err_msg)
    if not m:
        return default
    minutes = int(m.group(1)) if m.group(1) else 0
    seconds = float(m.group(2)) if m.group(2) else 0.0
    total = minutes * 60 + seconds
    # Cap so we don't lock out Groq for the rest of the day
    return min(total, 30 * 60)


def _build_static_fallback_prompt() -> str:
    """Used only when the KB router is unavailable (KB file missing)."""
    return _GENERIC_FALLBACK_PROMPT + _VOICE_FORMAT_RULES


# Initialize the KB router from the loaded KB text. None if KB is missing.
from app.core.kb_router import get_kb_router  # noqa: E402
_KB_TEXT = _load_knowledge_base()
get_kb_router(_KB_TEXT) if _KB_TEXT else None


async def _build_system_prompt_for_query(query: str) -> str:
    """
    Build the system prompt dynamically based on the user's query.

    Uses the KB router to fetch only the relevant section, then appends
    voice format rules. Falls back to a generic prompt if router is missing.
    """
    router = get_kb_router()
    if router is None:
        return _build_static_fallback_prompt()
    kb_chunk = await router.get_context_for_query(query)
    return kb_chunk + _VOICE_FORMAT_RULES


# Static fallback prompt used by `stream_messages()` when no query is available
# (e.g. agent.py calls with pre-built messages). Kept for backwards compat.
VOICE_SYSTEM_PROMPT = _build_static_fallback_prompt()


# ---------------------------------------------------------------------------
# Message format conversion
# ---------------------------------------------------------------------------

def history_to_messages(history: list[dict]) -> list[HumanMessage | AIMessage]:
    """Convert conversation history dicts to LangChain message objects."""
    messages = []
    for turn in history:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def _to_openai_format(messages: list) -> list[dict]:
    """Convert LangChain message objects to OpenAI-compatible dicts for OpenRouter."""
    role_map = {
        SystemMessage: "system",
        HumanMessage: "user",
        AIMessage: "assistant",
    }
    result = []
    for msg in messages:
        role = role_map.get(type(msg), "user")
        result.append({"role": role, "content": msg.content})
    return result


# ---------------------------------------------------------------------------
# LLM Client
# ---------------------------------------------------------------------------

class LLMClient:
    """
    Streaming LLM client.

    Primary:  OpenRouter — raw httpx async SSE, no extra abstraction layer.
    Fallback: Groq — langchain-groq, kicks in only if OpenRouter fails.
    """

    def __init__(self) -> None:
        settings = get_settings()

        # Groq — PRIMARY (low-latency LPU inference)
        # Repetition penalties suppress the "नहीं नहीं नहीं" loops that
        # smaller models fall into with multilingual content.
        self._groq = ChatGroq(
            model=settings.primary_model,
            api_key=settings.groq_api_key or "placeholder",
            temperature=0.3,            # slightly lower = less wandering
            max_tokens=500,             # voice responses should be short anyway
            streaming=True,
            model_kwargs={
                "frequency_penalty": 0.6,   # penalise tokens already used
                "presence_penalty": 0.4,    # penalise topics already covered
            },
        )

        # Shared httpx client for OpenRouter fallback — connection pooling
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5.0, read=30.0, write=5.0, pool=5.0),
        )

        # ── Groq circuit breaker ─────────────────────────────────────────────
        # When Groq returns 429 (rate limit), we mark it "down" until this
        # timestamp. Subsequent calls skip Groq entirely and go straight to
        # OpenRouter. Saves ~135ms per turn that would have been wasted on a
        # known-failing call. Reset when timestamp passes.
        self._groq_unavailable_until: float = 0.0

    async def _stream_openrouter(
        self, messages: list
    ) -> AsyncGenerator[str, None]:
        """
        Stream tokens from OpenRouter using raw async SSE over httpx.

        Parses the SSE 'data:' lines directly — no langchain overhead.
        Logs time-to-first-token.
        """
        settings = get_settings()

        payload = {
            "model": settings.fallback_model,
            "messages": _to_openai_format(messages),
            "stream": True,
            "max_tokens": 150,
            "temperature": 0.6,
            "frequency_penalty": 0.6,
            "presence_penalty": 0.4,
            # Prefer Groq LPU on the fallback path too — keeps voice TTFT
            # under ~1.5s even when our direct Groq client is rate-limited.
            # OpenRouter's Groq quota is on a separate account from our
            # direct key, so this can recover from per-account 429s.
            # allow_fallbacks=True ensures we don't single-point-fail if
            # Groq's hardware itself is down — OpenRouter routes elsewhere.
            "provider": {
                "order": ["Groq"],
                "allow_fallbacks": True,
            },
        }
        headers = {
            "Authorization": f"Bearer {settings.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://treefe.com",   # OpenRouter wants a referer
            "X-Title": "Voice Agent",
        }

        start = time.perf_counter()
        ttft_logged = False

        async with self._http.stream(
            "POST",
            settings.openrouter_base_url,
            json=payload,
            headers=headers,
        ) as response:
            if response.status_code != 200:
                body = await response.aread()
                raise RuntimeError(
                    f"OpenRouter HTTP {response.status_code}: {body.decode()[:200]}"
                )

            async for raw_line in response.aiter_lines():
                if not raw_line.startswith("data: "):
                    continue

                data = raw_line[6:].strip()
                if data == "[DONE]":
                    break

                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue

                token: str = (
                    chunk.get("choices", [{}])[0]
                    .get("delta", {})
                    .get("content") or ""
                )

                if token:
                    if not ttft_logged:
                        ttft_ms = round((time.perf_counter() - start) * 1000, 2)
                        logger.info(
                            "llm_first_token",
                            provider="openrouter",
                            model=settings.fallback_model,
                            ttft_ms=ttft_ms,
                        )
                        ttft_logged = True
                    yield token

    async def _stream_groq(
        self, messages: list
    ) -> AsyncGenerator[str, None]:
        """Stream tokens from Groq via langchain-groq."""
        start = time.perf_counter()
        ttft_logged = False

        async for chunk in self._groq.astream(messages):
            token = chunk.content
            if not isinstance(token, str) or not token:
                continue
            if not ttft_logged:
                ttft_ms = round((time.perf_counter() - start) * 1000, 2)
                logger.info(
                    "llm_first_token",
                    provider="groq",
                    model=get_settings().primary_model,
                    ttft_ms=ttft_ms,
                )
                ttft_logged = True
            yield token

    async def stream(
        self,
        transcript: str,
        history: list[dict],
        language_code: str,
        session_id: str,
    ) -> AsyncGenerator[str, None]:
        """
        Build messages from transcript + history, then stream a response.

        Uses the KB router to inject only the relevant knowledge section
        (instead of dumping the whole KB into every call).

        Tries Groq first. On any failure, falls back to OpenRouter.
        Raises LLMError only if both fail.
        """
        # Per-query system prompt: routes user query to the relevant KB section
        system_prompt = await _build_system_prompt_for_query(transcript)

        # Keep only last 4 turns (2 user + 2 assistant) to avoid topic bleed
        # from earlier unrelated conversations polluting the current answer.
        recent_history = history[-4:] if len(history) > 4 else history
        prior_messages = history_to_messages(recent_history)
        all_messages = (
            [SystemMessage(content=system_prompt)]
            + prior_messages
            + [HumanMessage(content=transcript)]
        )

        async for token in self.stream_messages(
            all_messages, language_code=language_code, session_id=session_id
        ):
            yield token

    async def stream_messages(
        self,
        messages: list,
        language_code: str = "",
        session_id: str = "",
    ) -> AsyncGenerator[str, None]:
        """
        Stream from pre-built LangChain message list.

        Used by the agent runner when it has already assembled messages
        (e.g. with tool context injected into the system prompt).
        """
        settings = get_settings()
        groq_exc: Exception | None = None
        now = time.time()

        # --- Try Groq (primary) — unless circuit breaker is open ---
        if now < self._groq_unavailable_until:
            cooldown_left = round(self._groq_unavailable_until - now, 1)
            logger.info(
                "groq_skipped_circuit_breaker_open",
                session_id=session_id,
                cooldown_left_s=cooldown_left,
            )
            groq_exc = RuntimeError(
                f"Groq circuit breaker open ({cooldown_left}s left)"
            )
        else:
            try:
                logger.info(
                    "llm_request_start",
                    provider="groq",
                    model=settings.primary_model,
                    session_id=session_id,
                    language=language_code,
                )
                async for token in self._stream_groq(messages):
                    yield token
                return
            except Exception as exc:
                groq_exc = exc
                # Detect 429 rate limit and open the circuit breaker
                err_str = str(exc).lower()
                if "rate_limit" in err_str or "429" in err_str:
                    # Try to parse the "try again in Xm Ys" hint, default 60s
                    cooldown_s = _parse_groq_cooldown(str(exc), default=60.0)
                    self._groq_unavailable_until = time.time() + cooldown_s
                    logger.warning(
                        "groq_rate_limited_circuit_open",
                        session_id=session_id,
                        cooldown_s=cooldown_s,
                    )
                else:
                    logger.warning(
                        "groq_failed_falling_back",
                        session_id=session_id,
                        error=str(exc),
                        error_type=type(exc).__name__,
                    )

        # --- Fallback: OpenRouter ---
        try:
            logger.info(
                "llm_request_start",
                provider="openrouter",
                model=settings.fallback_model,
                session_id=session_id,
                language=language_code,
            )
            async for token in self._stream_openrouter(messages):
                yield token
            return

        except Exception as or_exc:
            logger.error(
                "llm_both_providers_failed",
                session_id=session_id,
                groq_error=str(groq_exc),
                openrouter_error=str(or_exc),
            )
            raise LLMError(
                message="Both Groq and OpenRouter failed to generate a response.",
                details={
                    "fallback_attempted": True,
                    "groq_error": str(groq_exc),
                    "openrouter_error": str(or_exc),
                },
            )


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_llm_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    """Get or create the singleton LLM client."""
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client
