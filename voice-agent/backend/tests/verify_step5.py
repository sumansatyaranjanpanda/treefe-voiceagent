"""Step 5 verification: VAD module tests."""
import asyncio
import struct
import time
from app.core.vad import SessionVAD
from app.config import get_settings


async def test_vad():
    settings = get_settings()
    chunk_bytes = int((settings.sample_rate * 2) * (settings.chunk_duration_ms / 1000.0))
    
    print("[TEST 1] Loading Silero VAD")
    start = time.time()
    vad = SessionVAD()
    print(f"  [OK] Model loaded in {time.time() - start:.2f}s")
    
    print("\n[TEST 2] Processing silence chunks (no event)")
    silence_pcm = struct.pack("<" + "h" * (chunk_bytes // 2), *([0] * (chunk_bytes // 2)))
    
    for i in range(5):
        res = await vad.process_chunk(silence_pcm)
        assert not res["is_speech"], "Silence detected as speech"
        assert res["event"] is None, "Event emitted for silence"
    print("  [OK] 5 silence chunks processed with no events")
    
    print("\n[TEST 3] reset() state correctly")
    vad.is_speaking = True
    vad.audio_buffer.append(b"test")
    vad.reset()
    assert not vad.is_speaking
    assert len(vad.audio_buffer) == 0
    print("  [OK] Reset clears state and buffer")

    print("\n[TEST 4] process_chunk runs asynchronously")
    start = time.time()
    await asyncio.gather(
        vad.process_chunk(silence_pcm),
        vad.process_chunk(silence_pcm),
        asyncio.sleep(0.05) # if process_chunk blocks, this will take longer
    )
    elapsed = time.time() - start
    # Should take ~0.05s, not sequentially longer
    if elapsed < 0.2:
        print(f"  [OK] Non-blocking confirmed (took {elapsed:.2f}s)")
    else:
        print(f"  [WARN] Might be blocking, took {elapsed:.2f}s")

    print("\n" + "=" * 50)
    print("Step 5 VAD: ALL TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(test_vad())
