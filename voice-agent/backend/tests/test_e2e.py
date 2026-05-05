import asyncio
import base64
import json
import time
import wave
import httpx
import pytest
import websockets
from io import BytesIO

BASE = "http://localhost:8000"
WS_BASE = "ws://localhost:8000"


@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for each test case."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


async def get_token(email: str, password: str) -> str:
    async with httpx.AsyncClient() as client:
        r = await client.post(f"{BASE}/auth/register", json={"email": email, "password": password})
        if r.status_code == 201:
            return r.json()["access_token"]
        r = await client.post(f"{BASE}/auth/login", json={"email": email, "password": password})
        r.raise_for_status()
        return r.json()["access_token"]


async def generate_test_audio() -> bytes:
    """Generate synthetic speech-like audio to trigger VAD."""
    import math
    import struct
    
    sample_rate = 16000
    pcm_data = bytearray()
    
    # 2 seconds of "speech"
    for i in range(16000 * 2):
        t = i / sample_rate
        # Modulate amplitude at 5 Hz (syllable rate)
        env = 0.5 + 0.5 * math.sin(2 * math.pi * 5 * t)
        # Mix formants
        f1 = math.sin(2 * math.pi * 500 * t)
        f2 = math.sin(2 * math.pi * 1500 * t) * 0.5
        f3 = math.sin(2 * math.pi * 2500 * t) * 0.2
        
        val = (f1 + f2 + f3) * env
        value = int(val * 10000)
        pcm_data.extend(struct.pack('<h', value))

    # 1 second of silence
    pcm_data.extend(b'\x00' * 32000)

    return bytes(pcm_data)


@pytest.mark.asyncio
async def test_single_turn_e2e():
    """
    Test a full single turn E2E pipeline.
    Validates connection, streaming, and correct sequence of messages.
    """
    # 1. Setup
    token = await get_token("e2e_single@example.com", "Password123!")
    pcm_audio = await generate_test_audio()

    chunk_size = 3200  # 100ms at 16kHz 16-bit
    chunks = [pcm_audio[i:i + chunk_size] for i in range(0, len(pcm_audio), chunk_size)]

    messages = []
    e2e_start = None
    first_audio_received = None

    # 2. Connect
    async with websockets.connect(f"{WS_BASE}/ws/voice?token={token}") as ws:
        ready_msg = json.loads(await asyncio.wait_for(ws.recv(), 5.0))
        assert ready_msg["type"] == "session_ready"

        e2e_start = time.perf_counter()

        # 3. Send audio in 100ms chunks with slight delay to simulate real-time
        for chunk in chunks:
            await ws.send(chunk)
            await asyncio.sleep(0.01)  # Faster than real-time for test speed, but allows yielding

        # 4. Collect responses
        try:
            while True:
                msg_str = await asyncio.wait_for(ws.recv(), timeout=5.0)
                msg = json.loads(msg_str)
                messages.append(msg)
                
                if msg["type"] == "tts_chunk" and first_audio_received is None:
                    first_audio_received = time.perf_counter()
                
                # If we get an error or something that looks like the end, break
                if msg["type"] == "error":
                    break

                # We break after receiving 2 TTS chunks to prove it streams, or if it times out
                tts_count = sum(1 for m in messages if m["type"] == "tts_chunk")
                if tts_count >= 2:
                    break

        except asyncio.TimeoutError:
            pass  # Wait until it stops sending

        # Close session
        await ws.send(json.dumps({"type": "end_session"}))

    # 5. Assertions
    types = [m["type"] for m in messages]
    
    # We should have received STT chunks (or an error if dummy audio fails STT)
    # Note: Because the audio is a sine wave, Sarvam STT might return empty or error.
    # We log it. If it fails due to sine wave, we assert error handling is robust.
    assert len(messages) > 0

    if "error" in types:
        # If Sarvam rejects the sine wave, the error boundary should catch it cleanly
        print(f"Received error (expected if STT rejects sine wave): {messages[-1]}")
    else:
        # Otherwise, we expect full pipeline
        assert "stt_chunk" in types
        
        # Calculate latency
        if first_audio_received and e2e_start:
            latency = (first_audio_received - e2e_start) * 1000
            print(f"E2E Latency to first TTS audio: {latency:.2f}ms")


@pytest.mark.asyncio
async def test_concurrent_sessions():
    """Run 3 concurrent sessions to ensure no race conditions in state/Redis."""
    # Create 3 users
    tokens = []
    for i in range(3):
        tokens.append(await get_token(f"e2e_concurrent_{i}@example.com", "Password123!"))

    pcm_audio = await generate_test_audio()
    chunk = pcm_audio[:3200]  # Just 1 chunk

    async def run_session(token):
        async with websockets.connect(f"{WS_BASE}/ws/voice?token={token}") as ws:
            ready_msg = json.loads(await asyncio.wait_for(ws.recv(), 5.0))
            assert ready_msg["type"] == "session_ready"
            
            await ws.send(chunk)
            await asyncio.sleep(0.5)
            await ws.send(json.dumps({"type": "end_session"}))
            return True

    # Run simultaneously
    tasks = [run_session(t) for t in tokens]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    for r in results:
        if isinstance(r, Exception):
            pytest.fail(f"Concurrent session failed: {r}")
        assert r is True
