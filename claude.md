# VOICE AGENT — CLAUDE CODE BUILD GUIDE
> Sarvam AI · Groq/Claude · FastAPI · LangGraph · Redis · PostgreSQL · Next.js

---

## GROUND RULES (never skip)
- After **every step**: self-review code → fix logic bugs, edge cases, missing error handling
- Every function: structured logging + try/except + docstring
- Every external call: retry with exponential backoff (tenacity)
- Every WS handler: graceful disconnect + cleanup
- Verification = run the commands, check output, fix failures before moving on

---

## STEP 1 — Repo Scaffold + Env

```
voice-agent/
├── backend/  (FastAPI)
└── frontend/ (Next.js)
```

**Do:**
1. `mkdir -p voice-agent/{backend/app/{api,core,memory,models,db},backend/tests,frontend}`
2. Create `backend/pyproject.toml` — deps: `fastapi uvicorn[standard] websockets python-dotenv pydantic-settings tenacity structlog redis[hiredis] asyncpg sqlalchemy[asyncio] alembic langgraph langchain-groq langchain-anthropic groq anthropic httpx python-jose[cryptography] passlib bcrypt pytest pytest-asyncio`
3. Create `backend/.env.example`:
   ```
   SARVAM_API_KEY=
   GROQ_API_KEY=
   ANTHROPIC_API_KEY=
   REDIS_URL=redis://localhost:6379
   DATABASE_URL=postgresql+asyncpg://user:pass@localhost/voiceagent
   JWT_SECRET=changeme
   ENVIRONMENT=development
   LOG_LEVEL=INFO
   ```
4. Create `backend/app/config.py` — `pydantic-settings` BaseSettings, reads `.env`, typed fields, `@lru_cache` singleton
5. Create `backend/app/logger.py` — structlog with JSON renderer in prod, colored in dev, bound with `request_id`

**VERIFY:**
```bash
cd backend && pip install -e ".[dev]"
python -c "from app.config import get_settings; s=get_settings(); print(s.environment)"
python -c "from app.logger import get_logger; get_logger(__name__).info('ok')"
```
Fix any import errors before continuing.

---

## STEP 2 — Custom Exceptions + Middleware

**Do:**
1. `app/exceptions.py` — hierarchy:
   ```python
   VoiceAgentError(Exception)
     ├── STTError
     ├── TTSError
     ├── LLMError (has .fallback_attempted bool)
     ├── SessionError
     ├── RateLimitError
     └── AuthError
   ```
   Each has: `message`, `code`, `details` dict, `__str__`

2. `app/middleware.py`:
   - `RequestIDMiddleware` — injects UUID into structlog context
   - `LoggingMiddleware` — logs method, path, status, latency
   - `ErrorHandlerMiddleware` — catches all exceptions → structured JSON `{error, code, request_id}`
   - CORS: allow configured origins

3. `app/main.py` — create FastAPI app, register middlewares in correct order (error → logging → requestid → CORS)

**VERIFY:**
```bash
uvicorn app.main:app --reload &
curl -s http://localhost:8000/docs | grep -q "openapi" && echo "OK"
curl -s http://localhost:8000/nonexistent | python -m json.tool
kill %1
```
Response must be JSON with `error` + `request_id`. Fix if plain text.

---

## STEP 3 — Database + Redis

**Do:**
1. `app/db/postgres.py`:
   - Async SQLAlchemy engine with pool (min=5, max=20, recycle=3600)
   - `get_db()` async context manager
   - `init_db()` called on startup
   - Tables: `users(id,email,hashed_pw,created_at)`, `sessions(id,user_id,started_at,ended_at,message_count)`, `messages(id,session_id,role,content,language,created_at)`

2. `app/memory/redis_client.py`:
   - `asyncio-redis` pool, `get_redis()` singleton
   - helpers: `setex_json`, `get_json`, `delete`, `incr_with_ttl`
   - rate limiter: `check_rate_limit(user_id, limit=60, window=60)` → raises `RateLimitError`

3. `app/db/migrations/` — Alembic config pointing to async engine

**VERIFY:**
```bash
# needs docker compose up -d postgres redis
alembic upgrade head
python -c "
import asyncio
from app.db.postgres import init_db
from app.memory.redis_client import get_redis
async def t():
    await init_db()
    r = await get_redis()
    await r.set('test','1')
    print('DB+Redis OK')
asyncio.run(t())
"
```

---

## STEP 4 — Auth (JWT)

**Do:**
1. `app/models/user.py` — Pydantic: `UserCreate`, `UserLogin`, `UserOut`, `TokenPair`
2. `app/api/auth.py`:
   - `POST /auth/register` — hash pw (bcrypt), insert user, return tokens
   - `POST /auth/login` — verify pw, return `{access_token, refresh_token}`
   - `POST /auth/refresh` — validate refresh → new access token
   - `get_current_user()` dependency — decodes JWT, raises `AuthError` if invalid
   - Access token TTL: 15min, Refresh: 7d

**VERIFY:**
```bash
uvicorn app.main:app --reload &
TOKEN=$(curl -s -X POST localhost:8000/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email":"test@x.com","password":"Test1234!"}' | python -m json.tool | grep access_token | cut -d'"' -f4)
echo "Token: ${TOKEN:0:20}..."
curl -s localhost:8000/auth/me -H "Authorization: Bearer $TOKEN" | python -m json.tool
kill %1
```

---

## STEP 5 — Sarvam STT Client

**Do:**
1. `app/core/stt.py` — `SarvamSTTClient`:
   ```python
   async def transcribe(self, audio_bytes: bytes, language_hint: str = "auto") -> STTResult:
       # STTResult: text, language_code, confidence, duration_ms
   ```
   - POST to `https://api.sarvam.ai/speech-to-text`
   - Headers: `api-subscription-key: {SARVAM_API_KEY}`
   - Audio: base64-encode PCM → send as `wav` with `audio/wav`
   - Retry: `@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1,max=8))`
   - Log: attempt number, latency, detected language
   - Raise `STTError` on all failures with original status code in details

2. `app/core/vad.py` — `VADProcessor`:
   - Silero VAD via `torch` (lazy-loaded)
   - `process_chunk(pcm_bytes) -> bool` (speech detected?)
   - `is_speech_ended(history: list[bool], silence_ms=800) -> bool`
   - Fallback: energy-based VAD if torch unavailable (log warning)

**VERIFY:**
```bash
python -c "
import asyncio, os
from app.core.stt import SarvamSTTClient
# test with 1 second of silence wav
import wave, struct
buf = struct.pack('<' + 'h'*16000, *([0]*16000))
client = SarvamSTTClient()
async def t():
    r = await client.transcribe(buf)
    print('STT OK, lang:', r.language_code)
asyncio.run(t())
"
python -c "from app.core.vad import VADProcessor; v=VADProcessor(); print('VAD OK')"
```

---

## STEP 6 — Sarvam TTS Client

**Do:**
1. `app/core/tts.py` — `SarvamTTSClient`:
   ```python
   async def synthesize(self, text: str, language: str = "hi-IN", speaker: str = "meera") -> TTSResult:
       # TTSResult: audio_bytes (wav), duration_ms, sample_rate
   
   async def synthesize_stream(self, text: str, ...) -> AsyncGenerator[bytes, None]:
       # chunk audio for streaming playback
   ```
   - POST `https://api.sarvam.ai/text-to-speech`
   - Supported languages: `hi-IN, en-IN, bn-IN, gu-IN, kn-IN, ml-IN, mr-IN, od-IN, pa-IN, ta-IN, te-IN`
   - `synthesize_stream`: split text at sentence boundaries → yield chunks
   - Retry + `TTSError` on failure
   - Cache: store `sha256(text+lang) → audio_bytes` in Redis TTL 1hr

**VERIFY:**
```bash
python -c "
import asyncio
from app.core.tts import SarvamTTSClient
async def t():
    c = SarvamTTSClient()
    r = await c.synthesize('नमस्ते, मैं आपकी कैसे मदद कर सकता हूँ?', 'hi-IN')
    open('/tmp/test.wav','wb').write(r.audio_bytes)
    print(f'TTS OK: {r.duration_ms}ms, {len(r.audio_bytes)} bytes')
asyncio.run(t())
"
```

---

## STEP 7 — LLM Clients (Groq + Claude Fallback)

**Do:**
1. `app/core/llm.py`:
   ```python
   class LLMRouter:
       async def chat(self, messages: list, system: str, stream: bool=True) -> AsyncGenerator[str, None]:
           # 1. try Groq llama-3.3-70b-versatile
           # 2. on LLMError → log warning → try Claude claude-sonnet-4-5
           # 3. on both fail → raise LLMError(fallback_attempted=True)
   ```
   - Groq: `langchain-groq` `ChatGroq`, temperature=0.7, max_tokens=512
   - Claude: `langchain-anthropic` `ChatAnthropic`
   - Both: streaming via `astream()`
   - System prompt injected as SystemMessage
   - Structured logging: provider, model, latency, token counts, fallback used
   - Retry each provider once before switching

**VERIFY:**
```bash
python -c "
import asyncio
from app.core.llm import LLMRouter
async def t():
    router = LLMRouter()
    async for chunk in router.chat([{'role':'user','content':'Say hi in Hindi in 5 words'}], 'You are helpful'):
        print(chunk, end='', flush=True)
    print('\nLLM OK')
asyncio.run(t())
"
```

---

## STEP 8 — LangGraph Agent

**Do:**
1. `app/core/agent.py` — LangGraph `StateGraph`:

   **State schema:**
   ```python
   class AgentState(TypedDict):
       session_id: str
       user_id: str
       messages: list[BaseMessage]
       current_language: str
       detected_intent: str
       is_interrupted: bool
       context: dict
   ```

   **Nodes:**
   - `detect_language` — from last user msg, update `current_language`
   - `detect_intent` — classify: question/command/chit-chat/escalate
   - `retrieve_context` — fetch last 10 msgs from Redis session
   - `generate_response` — call `LLMRouter.chat()`, stream tokens
   - `update_memory` — persist to Redis + PostgreSQL async
   - `check_interrupt` — if `is_interrupted=True` → stop generation early

   **Edges:** START→detect_language→detect_intent→retrieve_context→generate_response→update_memory→END
   
   **Interrupt edge:** check_interrupt after every streaming token batch

2. `app/core/interrupt.py` — `InterruptManager`:
   - `set_interrupt(session_id)` → Redis flag TTL 5s
   - `check_interrupt(session_id) -> bool`
   - `clear_interrupt(session_id)`

**VERIFY:**
```bash
python -c "
import asyncio
from app.core.agent import build_agent_graph
async def t():
    g = build_agent_graph()
    state = {'session_id':'test','user_id':'u1','messages':[],'current_language':'hi-IN','detected_intent':'','is_interrupted':False,'context':{}}
    from langchain_core.messages import HumanMessage
    state['messages'].append(HumanMessage(content='नमस्ते'))
    result = await g.ainvoke(state)
    print('Agent OK, intent:', result['detected_intent'])
asyncio.run(t())
"
```

---

## STEP 9 — WebSocket Voice Endpoint

**Do:**
1. `app/models/messages.py` — Pydantic WS protocol:
   ```python
   # Client → Server
   AudioChunk(type='audio_chunk', data: str, session_id: str)  # base64 PCM
   InterruptSignal(type='interrupt', session_id: str)
   StartSession(type='start_session', language_hint: str)
   
   # Server → Client
   TranscriptPartial(type='transcript_partial', text: str)
   TranscriptFinal(type='transcript_final', text: str, language: str, confidence: float)
   AgentThinking(type='thinking')
   AgentTokenChunk(type='token_chunk', text: str)
   AudioChunkOut(type='audio_chunk', data: str, is_final: bool)
   ErrorMsg(type='error', code: str, message: str)
   StateChange(type='state_change', state: Literal['listening','processing','speaking','idle'])
   ```

2. `app/api/voice.py` — `WebSocket /ws/voice/{session_id}`:
   ```
   connect → auth JWT from query param → init session → send state:listening
   
   recv loop:
     audio_chunk  → buffer → VAD → if speech_ended → STT → send transcript_final
                                  → agent.invoke() → stream tokens → TTS chunks → send audio
     interrupt    → InterruptManager.set_interrupt() → stop TTS stream → state:listening
     disconnect   → cleanup session → log duration + message_count
   ```
   - Audio buffer: `collections.deque(maxlen=50)` of PCM chunks
   - Pipeline runs in `asyncio.Task`, cancellable on interrupt
   - Rate limit check before each STT call
   - All exceptions caught → send `ErrorMsg` → continue (don't close WS)

3. `app/api/health.py` — `GET /health` → `{status, redis, postgres, sarvam_reachable, uptime}`

**VERIFY:**
```bash
# run full integration test
python -m pytest tests/test_websocket.py -v
# must pass: connect, send_audio, receive_transcript, receive_audio, interrupt, disconnect
```

---

## STEP 10 — Session Management + Rate Limiting

**Do:**
1. `app/memory/session.py` — `SessionManager`:
   ```python
   async def create_session(user_id, language) -> Session
   async def get_session(session_id) -> Session | None
   async def append_message(session_id, role, content, language)
   async def get_history(session_id, limit=10) -> list[Message]
   async def end_session(session_id)
   ```
   - Redis key: `session:{session_id}` TTL 2h, JSON
   - On `end_session`: flush to PostgreSQL, delete Redis key

2. Add to `redis_client.py`:
   - Sliding window rate limiter using sorted sets
   - `check_rate_limit(key, limit, window_seconds)` → `(allowed: bool, remaining: int, reset_at: datetime)`

**VERIFY:**
```bash
python -c "
import asyncio
from app.memory.session import SessionManager
async def t():
    sm = SessionManager()
    s = await sm.create_session('user1', 'hi-IN')
    await sm.append_message(s.id, 'user', 'test', 'hi-IN')
    h = await sm.get_history(s.id)
    assert len(h)==1
    await sm.end_session(s.id)
    print('Session OK')
asyncio.run(t())
"
```

---

## STEP 11 — Docker Compose + Production Config

**Do:**
1. `docker-compose.yml`:
   ```yaml
   services:
     postgres: image: postgres:16-alpine, healthcheck, volume
     redis: image: redis:7-alpine, healthcheck, aof persistence
     backend:
       build: ./backend
       depends_on: [postgres, redis]
       env_file: .env
       ports: 8000:8000
       command: uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
   ```

2. `backend/Dockerfile`:
   - `python:3.11-slim`, non-root user, `pip install --no-cache-dir`, copy app
   - HEALTHCHECK: `curl -f http://localhost:8000/health`

3. `backend/app/main.py` startup events:
   - `init_db()`, `get_redis()` ping, log startup config (mask secrets)

**VERIFY:**
```bash
docker compose up --build -d
sleep 10
curl -s http://localhost:8000/health | python -m json.tool
# must show: status:ok, redis:ok, postgres:ok
docker compose logs backend | grep -v ERROR
```

---

## STEP 12 — Backend Tests

**Do:** Write pytest tests for each:

`tests/test_stt.py` — mock HTTP, test retry on 429, test STTError on 500  
`tests/test_tts.py` — mock HTTP, test cache hit, test stream chunking  
`tests/test_vad.py` — silence → no speech, speech signal → detected  
`tests/test_agent.py` — mock LLM, test all graph nodes, test interrupt  
`tests/test_websocket.py` — `TestClient`, full audio→transcript→response cycle

**VERIFY:**
```bash
cd backend && pytest tests/ -v --tb=short --cov=app --cov-report=term-missing
# target: >80% coverage, 0 failures
```
Fix all failures. If coverage <80% add targeted tests.

---

## STEP 13 — Next.js Project Setup

**Do:**
```bash
cd frontend
npx create-next-app@latest . --typescript --tailwind --app --src-dir=no
npm install framer-motion zustand @radix-ui/react-dialog class-variance-authority clsx
```

Create `types/voice.ts` — mirror all WS message types from Step 9 as TypeScript interfaces

Create `lib/audioUtils.ts`:
- `pcmToWav(pcmBuffer, sampleRate=16000) -> ArrayBuffer`
- `float32ToPCM16(float32: Float32Array) -> Int16Array`
- `base64ToArrayBuffer(b64: string) -> ArrayBuffer`
- `arrayBufferToBase64(buf: ArrayBuffer) -> string`

Create `lib/api.ts` — REST client with `Authorization: Bearer` header injection

**VERIFY:**
```bash
npm run build 2>&1 | tail -5
# must show: compiled successfully
```

---

## STEP 14 — Core React Hooks

**Do:**

1. `hooks/useAudioCapture.ts`:
   - `getUserMedia({audio: {sampleRate:16000, channelCount:1, echoCancellation:true, noiseSuppression:true}})`
   - `ScriptProcessor` (4096 buffer) → `float32ToPCM16` → emit chunks
   - `start() / stop() / getAnalyser()` for visualizer
   - Cleanup: disconnect nodes, stop tracks on unmount

2. `hooks/useAudioPlayer.ts`:
   - Queue of base64 WAV chunks
   - Decode with `AudioContext.decodeAudioData`
   - Chain buffers seamlessly (track endTime, schedule next at endTime)
   - `play(chunk) / stop() / isSpeaking: boolean`

3. `hooks/useVoiceWebSocket.ts`:
   - Connect to `ws://backend/ws/voice/{sessionId}?token={jwt}`
   - Send audio chunks every 250ms while recording
   - Receive + dispatch all server message types
   - Reconnect: exponential backoff, max 5 attempts
   - Exposes: `{status, transcript, agentText, sendInterrupt, isConnected}`

**VERIFY:**
```bash
npm run type-check
# 0 TypeScript errors
```

---

## STEP 15 — Animated UI Components

> Target aesthetic: dark glassmorphism, fluid gradients, GPT/Perplexity voice orb feel

**Do:**

1. `components/VoiceOrb.tsx`:
   - States: `idle | listening | thinking | speaking`
   - **idle**: static dark sphere, subtle shimmer
   - **listening**: pulsing rings animated outward, microphone glyph, cyan-blue glow
   - **thinking**: rotating gradient mesh, morphing blob, yellow/amber glow
   - **speaking**: rippling concentric circles synced to audio amplitude, green glow
   - Framer Motion: `useSpring`, `useMotionValue`, `animate` variants
   - All transitions: spring physics, no linear easing

2. `components/WaveformVisualizer.tsx`:
   - Canvas 2D, `requestAnimationFrame`
   - Read from `AnalyserNode.getByteTimeDomainData`
   - Render: mirrored bar chart, bars colored with gradient (blue→purple)
   - Smooth: bars lerp toward target height each frame
   - Hidden when idle

3. `components/TranscriptFeed.tsx`:
   - Auto-scroll to bottom
   - User bubbles: right-aligned, glass card
   - Agent bubbles: left-aligned, gradient border, token-by-token reveal
   - Framer `AnimatePresence` for enter/exit
   - Language badge on each bubble (flag emoji + code)

4. `components/StatusIndicator.tsx`:
   - Pill badge: `● Listening` / `◌ Thinking...` / `▶ Speaking` / `○ Idle`
   - Color-coded dot with pulse animation per state
   - Framer layout animation on text change

5. `components/LanguagePill.tsx` — detected lang with flag, fade-in on change

6. `components/ConversationHistory.tsx` — scrollable session list, click to restore

**VERIFY:**
```bash
npm run build
# 0 errors, 0 warnings about missing deps
```

---

## STEP 16 — Voice Agent Page

**Do:**
1. `app/voice/page.tsx` — main layout:
   ```
   ┌─────────────────────────────────────┐
   │  Logo        LanguagePill  Status   │  ← top bar
   │                                     │
   │         [  WaveformVisualizer  ]    │
   │                                     │
   │              VoiceOrb               │  ← center, large
   │                                     │
   │         StatusIndicator             │
   │                                     │
   │  ConversationHistory | Transcript   │  ← bottom split
   └─────────────────────────────────────┘
   ```
   - Dark bg: `radial-gradient(ellipse at center, #0d1117 0%, #000 100%)`
   - `useVoiceWebSocket` → pipe to components
   - Hold-to-speak button (mobile) + click-to-toggle (desktop)
   - Interrupt button: visible only while agent is speaking, red pulse
   - Keyboard: `Space` = toggle mic, `Esc` = interrupt

2. `app/layout.tsx` — Google Fonts (`Geist Mono` + `Bricolage Grotesque`), dark theme meta, bg

3. `app/page.tsx` — landing: animated hero, "Start Talking" CTA, supported languages grid, animated in with stagger

**VERIFY:**
```bash
npm run dev &
# open http://localhost:3000 — check:
# - no console errors
# - orb renders, animations play
# - connects to backend WS (if running)
# - responsive on 375px mobile width
```

---

## STEP 17 — Integration + E2E Test

**Do:**
1. Start full stack: `docker compose up -d && cd frontend && npm run dev`
2. Manual test checklist (run each, log pass/fail):
   - [ ] Page loads, no console errors
   - [ ] WS connects with valid JWT
   - [ ] Speak Hindi → transcript appears
   - [ ] Agent responds in Hindi → audio plays
   - [ ] Interrupt mid-response → stops immediately
   - [ ] Language auto-switches for English input
   - [ ] Rate limit: >60 msgs/min → error toast
   - [ ] Backend restart → frontend reconnects
   - [ ] Mobile layout correct at 375px

3. `tests/test_e2e.py` — pytest + `websockets` lib:
   - Mock STT/TTS → test full pipeline
   - Assert: state transitions, message ordering, cleanup on disconnect

**VERIFY:**
```bash
pytest tests/test_e2e.py -v
# all pass
docker compose logs --tail=50 | grep -c ERROR
# should be 0
```

---

## STEP 18 — Final Self-Review Pass

**Claude: run this checklist on every file you created:**

```
SECURITY
[ ] No secrets hardcoded, all from env
[ ] JWT validated on every WS connection
[ ] SQL: all queries parameterized (no f-strings)
[ ] Rate limiting active on voice endpoint

RELIABILITY  
[ ] All external calls have retry + timeout
[ ] WS disconnect always cleans up tasks + session
[ ] Redis/PG down → graceful error, not crash
[ ] LLM fallback tested

PERFORMANCE
[ ] TTS responses cached in Redis
[ ] DB queries use indexes (session_id, user_id)
[ ] Audio chunks streamed, not buffered entirely

LOGGING
[ ] Every error logged with context (session_id, user_id)
[ ] No sensitive data (audio, PII) in logs
[ ] Startup logs show config (masked secrets)

FRONTEND
[ ] All 4 orb states animate correctly
[ ] No memory leaks (AudioContext closed on unmount)
[ ] WS cleanup on page unload (beforeunload event)
[ ] Loading states for all async operations
```

**Fix every unchecked item before declaring done.**

---

## QUICK REFERENCE

| Service | Port | URL |
|---------|------|-----|
| Backend API | 8000 | `http://localhost:8000/docs` |
| WebSocket | 8000 | `ws://localhost:8000/ws/voice/{id}` |
| Frontend | 3000 | `http://localhost:3000` |
| Redis | 6379 | — |
| PostgreSQL | 5432 | — |

**Sarvam endpoints:**
- STT: `POST https://api.sarvam.ai/speech-to-text`
- TTS: `POST https://api.sarvam.ai/text-to-speech`
- Header: `api-subscription-key: {key}`

**Key languages:** `hi-IN, en-IN, bn-IN, gu-IN, kn-IN, ml-IN, mr-IN, pa-IN, ta-IN, te-IN`