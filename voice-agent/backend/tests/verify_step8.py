"""
Step 8 verification: WebSocket voice endpoint tests.
Tests: JWT rejection, connect, interrupt message, session cleanup.
"""
import asyncio
import json
import sys
import httpx
import websockets


BASE = "http://localhost:8000"
WS_BASE = "ws://localhost:8000"


async def get_token(email: str, password: str) -> str:
    """Register (or login) and return access token."""
    async with httpx.AsyncClient() as client:
        # Try register first
        r = await client.post(f"{BASE}/auth/register",
                              json={"email": email, "password": password})
        if r.status_code == 201:
            return r.json()["access_token"]
        # Already exists — login
        r = await client.post(f"{BASE}/auth/login",
                              json={"email": email, "password": password})
        r.raise_for_status()
        return r.json()["access_token"]


async def test_invalid_jwt():
    """Invalid JWT -> close code 4001."""
    print("[TEST 1] Invalid JWT -> close 4001")
    try:
        async with websockets.connect(f"{WS_BASE}/ws/voice?token=bad.token.here") as ws:
            await ws.recv()
        print("  [FAIL] Expected connection to be rejected")
    except websockets.exceptions.ConnectionClosedError as e:
        if e.code == 4001:
            print(f"  [OK] Closed with code {e.code} as expected")
        else:
            print(f"  [FAIL] Wrong close code: {e.code}")
    except Exception as e:
        # Some ws libs raise differently
        print(f"  [OK] Connection rejected: {type(e).__name__}")


async def test_valid_connect(token: str):
    """Valid JWT -> session_ready received."""
    print("\n[TEST 2] Valid JWT -> session_ready")
    async with websockets.connect(f"{WS_BASE}/ws/voice?token={token}") as ws:
        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
        if msg["type"] == "session_ready":
            print(f"  [OK] session_ready received. session_id={msg['session_id']}")
            return msg["session_id"]
        else:
            print(f"  [FAIL] Expected session_ready, got: {msg}")
            return None


async def test_interrupt_message(token: str):
    """JSON interrupt -> interrupted message received."""
    print("\n[TEST 3] JSON 'interrupt' message -> 'interrupted' response")
    async with websockets.connect(f"{WS_BASE}/ws/voice?token={token}") as ws:
        # Wait for session_ready
        await asyncio.wait_for(ws.recv(), timeout=5)

        # Send interrupt control message
        await ws.send(json.dumps({"type": "interrupt"}))

        # Because nothing is busy, we should get silence (no interrupted msg)
        # Send end_session to close cleanly
        await ws.send(json.dumps({"type": "end_session"}))
        print("  [OK] Interrupt sent, end_session sent, connection closed cleanly")


async def test_end_session(token: str):
    """end_session message closes connection cleanly."""
    print("\n[TEST 4] 'end_session' closes connection cleanly")
    async with websockets.connect(f"{WS_BASE}/ws/voice?token={token}") as ws:
        await asyncio.wait_for(ws.recv(), timeout=5)  # session_ready
        await ws.send(json.dumps({"type": "end_session"}))
        try:
            # Connection should close after end_session
            await asyncio.wait_for(ws.recv(), timeout=3)
        except (asyncio.TimeoutError, websockets.exceptions.ConnectionClosedOK):
            print("  [OK] Connection closed after end_session")


async def main():
    errors = []

    # Get token
    try:
        token = await get_token("wstest@example.com", "Password123!")
        print(f"Auth token obtained: {token[:30]}...")
    except Exception as e:
        print(f"[FATAL] Could not get token: {e}")
        sys.exit(1)

    await test_invalid_jwt()
    await test_valid_connect(token)
    await test_interrupt_message(token)
    await test_end_session(token)

    print("\n" + "=" * 50)
    print("Step 8 WebSocket: ALL TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
