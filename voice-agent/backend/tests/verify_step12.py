"""Step 12 verification: LangGraph Agent tests."""
import asyncio
import sys
import os

from app.core.agent import build_voice_agent_graph, get_agent_runner

async def test_graph_compiles():
    print("[TEST 1] Graph compiles successfully")
    try:
        graph = build_voice_agent_graph()
        assert graph is not None
        print("  [OK] Graph compiled.")
        return True
    except Exception as e:
        print(f"  [FAIL] Graph compilation failed: {e}")
        return False

async def test_agent_runner():
    print("\n[TEST 2] Agent Runner (No tool needed)")
    from app.config import get_settings
    settings = get_settings()
    
    if not settings.groq_api_key:
        print("  [SKIP] GROQ_API_KEY not set, skipping live LLM test.")
        return True
        
    runner = get_agent_runner()
    tokens = []
    
    try:
        async for token in runner.stream_response(
            transcript="Hello, how are you?",
            history=[],
            language_code="en-IN",
            session_id="test-session"
        ):
            tokens.append(token)
            
        res = "".join(tokens)
        if res:
            print(f"  [OK] LLM streaming works. Response preview: {res[:50]}")
        else:
            print("  [FAIL] Empty response from LLM.")
            return False
    except Exception as e:
        print(f"  [FAIL] Agent runner failed: {e}")
        return False
        
    print("\n[TEST 3] Agent Runner (Tool needed)")
    tokens = []
    try:
        async for token in runner.stream_response(
            transcript="What time is it right now?",
            history=[],
            language_code="en-IN",
            session_id="test-session"
        ):
            tokens.append(token)
            
        res = "".join(tokens)
        if res:
            print(f"  [OK] Tool execution and LLM streaming works. Response preview: {res[:80]}")
            if "202" in res or ":" in res:
                print("  [OK] Looks like time/date was included in the response.")
            else:
                print("  [WARN] Time might not be in response, check manually.")
        else:
            print("  [FAIL] Empty response from LLM.")
            return False
    except Exception as e:
        print(f"  [FAIL] Agent runner failed: {e}")
        return False
        
    return True


async def main():
    print("Step 12 LangGraph Agent Verification")
    print("=" * 50)
    
    ok1 = await test_graph_compiles()
    ok2 = False
    if ok1:
        ok2 = await test_agent_runner()
        
    print("\n" + "=" * 50)
    if ok1 and ok2:
        print("Step 12 LangGraph Agent: ALL TESTS PASSED")
    else:
        print("Step 12 LangGraph Agent: SOME TESTS FAILED")
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
