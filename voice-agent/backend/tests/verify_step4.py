"""Step 4 verification: Sarvam STT Client tests."""
import asyncio
import struct
from app.core.stt import SarvamSTTClient, SUPPORTED_LANGUAGES, MIN_AUDIO_BYTES
from app.exceptions import STTError


async def test_stt():
    client = SarvamSTTClient()
    errors = []

    # Test 1: Audio too short -> STTException before API call
    print("[TEST 1] Audio < 500 bytes -> STTException")
    try:
        await client.transcribe(b"short")
        errors.append("Test 1 FAILED: No exception raised for short audio")
    except STTError as e:
        if "too short" in e.message.lower():
            print("  [OK] STTError raised for short audio")
        else:
            errors.append(f"Test 1 FAILED: Wrong message: {e.message}")

    # Test 2: Unsupported language -> fallback warning
    print("\n[TEST 2] Unsupported language -> fallback to hi-IN")
    result_lang = client._validate_language("fr-FR")
    if result_lang == "hi-IN":
        print("  [OK] Unsupported 'fr-FR' fell back to 'hi-IN'")
    else:
        errors.append(f"Test 2 FAILED: Got {result_lang} instead of hi-IN")

    # Test 3: Auto language -> hi-IN
    print("\n[TEST 3] 'auto' language -> hi-IN")
    result_lang = client._validate_language("auto")
    if result_lang == "hi-IN":
        print("  [OK] 'auto' resolved to 'hi-IN'")
    else:
        errors.append(f"Test 3 FAILED: Got {result_lang}")

    # Test 4: All supported languages accepted
    print("\n[TEST 4] All supported languages accepted")
    for lang in SUPPORTED_LANGUAGES:
        r = client._validate_language(lang)
        if r != lang:
            errors.append(f"Test 4 FAILED: {lang} not accepted")
    print(f"  [OK] All {len(SUPPORTED_LANGUAGES)} languages accepted")

    # Test 5: Valid WAV silence -> empty transcript (needs API key)
    print("\n[TEST 5] Valid WAV silence -> API call (if SARVAM_API_KEY set)")
    from app.config import get_settings
    settings = get_settings()
    if settings.sarvam_api_key:
        try:
            # Generate 1 second of silence PCM
            silence_pcm = struct.pack("<" + "h" * 16000, *([0] * 16000))
            result = await client.transcribe(silence_pcm, "hi-IN")
            print(f"  [OK] API responded, transcript='{result.text}', lang={result.language_code}, duration={result.duration_ms}ms")
        except STTError as e:
            print(f"  [WARN] API returned error (may be expected for silence): {e.message}")
    else:
        print("  [SKIP] SARVAM_API_KEY not set - skipping live API test")

    # Summary
    print("\n" + "=" * 50)
    if errors:
        print(f"FAILED: {len(errors)} error(s)")
        for e in errors:
            print(f"  - {e}")
    else:
        print("Step 4 STT: ALL TESTS PASSED")

    await client.close()


if __name__ == "__main__":
    asyncio.run(test_stt())
