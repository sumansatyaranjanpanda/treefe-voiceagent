"""
WebSocket message type constants.

Defines the message contracts between the voice agent server and client.
Names align with the frontend's `ServerMessage` discriminated union in
useVoiceWebSocket.ts — keep both files in sync.
"""


class ServerMessageType:
    """Messages sent FROM server TO client."""
    SESSION_READY = "session_ready"
    STT_CHUNK = "stt_chunk"           # transcribed user speech (with is_final flag)
    LLM_CHUNK = "llm_chunk"           # streamed LLM token text
    TTS_CHUNK = "tts_chunk"           # base64 audio chunk for playback
    AUDIO_DONE = "audio_done"         # marks end of TTS stream
    INTERRUPTED = "interrupted"
    LANGUAGE_DETECTED = "language_detected"
    THINKING = "thinking"
    ERROR = "error"


class ClientMessageType:
    """Messages sent FROM client TO server (as JSON)."""
    AUDIO_CHUNK = "audio_chunk"
    INTERRUPT = "interrupt"
    END_SESSION = "end_session"
