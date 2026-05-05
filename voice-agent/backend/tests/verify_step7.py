"""Step 7 verification: LLM Client (OpenRouter primary + Groq fallback)."""
import asyncio
import re
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.llm import LLMClient, history_to_messages, VOICE_SYSTEM_PROMPT
from app.config import get_settings


MARKDOWN_PATTERN = re.compile(r"(\*\*|##|^- |^\* )", re.MULTILINE)


async def test_llm():
    settings = get_settings()
    errors = []

    # ------------------------------------------------------------------ #
    # TEST 1: history_to_messages conversion
    # ------------------------------------------------------------------ #
    print("[TEST 1] history_to_messages converts correctly")
    from langchain_core.messages import HumanMessage, AIMessage
    history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    msgs = history_to_messages(history)
    assert len(msgs) == 2, f"Expected 2 messages, got {len(msgs)}"
    assert isinstance(msgs[0], HumanMessage)
    assert isinstance(msgs[1], AIMessage)
    print("  [OK] history_to_messages works correctly")

    # ------------------------------------------------------------------ #
    # TEST 2: System prompt has all required rules
    # ------------------------------------------------------------------ #
    print("\n[TEST 2] VOICE_SYSTEM_PROMPT contains language/format rules")
    assert "markdown" in VOICE_SYSTEM_PROMPT.lower(), "Missing markdown rule"
    assert "language" in VOICE_SYSTEM_PROMPT.lower(), "Missing language rule"
    assert "sentences" in VOICE_SYSTEM_PROMPT.lower(), "Missing sentence limit rule"
    print("  [OK] System prompt has all required rules")

    # ------------------------------------------------------------------ #
    # TEST 3: Live OpenRouter test (primary)
    # ------------------------------------------------------------------ #
    print("\n[TEST 3] Live OpenRouter stream (English)")
    if not settings.openrouter_api_key:
        print("  [SKIP] OPENROUTER_API_KEY not set")
    else:
        client = LLMClient()
        tokens = []
        start = time.perf_counter()
        async for token in client.stream(
            transcript="Say hello in exactly one short sentence.",
            history=[],
            language_code="en-IN",
            session_id="test-session-1",
        ):
            tokens.append(token)

        elapsed = round((time.perf_counter() - start) * 1000, 1)
        response = "".join(tokens)

        if not response:
            errors.append("Test 3 FAILED: Empty response from OpenRouter")
        else:
            print(f"  [OK] Response ({elapsed}ms): {response[:100]}")

        markdown_found = MARKDOWN_PATTERN.search(response)
        if markdown_found:
            errors.append(f"Test 3 FAILED: Markdown in response: '{markdown_found.group()}'")
        else:
            print("  [OK] Zero markdown in response")

        if len(response) > 400:
            errors.append(f"Test 3 FAILED: Response too long ({len(response)} chars)")
        else:
            print(f"  [OK] Response length OK ({len(response)} chars)")

    # ------------------------------------------------------------------ #
    # TEST 4: Hindi/Hinglish in → same out
    # ------------------------------------------------------------------ #
    print("\n[TEST 4] Hinglish input -> Hinglish/Hindi output")
    if not settings.openrouter_api_key:
        print("  [SKIP] OPENROUTER_API_KEY not set")
    else:
        tokens = []
        async for token in client.stream(
            transcript="Aap kaise hain?",
            history=[],
            language_code="hi-IN",
            session_id="test-session-2",
        ):
            tokens.append(token)
        response = "".join(tokens)
        print(f"  Response preview: {response[:120]}")
        print("  [OK] (manual check above)")

    # ------------------------------------------------------------------ #
    # TEST 5: Kill OpenRouter key → Groq fallback fires
    # ------------------------------------------------------------------ #
    print("\n[TEST 5] Bad OpenRouter key -> Groq fallback fires")
    if not settings.groq_api_key:
        print("  [SKIP] GROQ_API_KEY not set")
    else:
        bad_client = LLMClient()

        # Force OpenRouter to fail by overriding the streaming method
        async def _broken_openrouter(messages):
            raise RuntimeError("Simulated OpenRouter outage")
            yield  # never reached

        bad_client._stream_openrouter = _broken_openrouter

        tokens = []
        async for token in bad_client.stream(
            transcript="Say one word: hello",
            history=[],
            language_code="en-IN",
            session_id="test-fallback",
        ):
            tokens.append(token)

        response = "".join(tokens)
        if response:
            print(f"  [OK] Groq fallback fired. Response: {response[:80]}")
            print("  [OK] Check logs for 'openrouter_failed_falling_back' event")
        else:
            errors.append("Test 5 FAILED: No response from Groq fallback")

    # ------------------------------------------------------------------ #
    print("\n" + "=" * 50)
    if errors:
        print(f"FAILED: {len(errors)} error(s)")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    else:
        print("Step 7 LLM: ALL TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(test_llm())
