# Voice Agent — Build Guide (OpenAI Realtime architecture)

This is the production architecture on the `openai-realtime-mini` branch.
The legacy Sarvam-based pipeline (Sarvam STT → Groq → Sarvam TTS) lives on
`main` for reference but is no longer maintained.

## 1. Architecture in one diagram

```
                          ┌──────────────────────────┐
                          │       BROWSER            │
                          │  (Next.js + Three.js)    │
                          └─────┬──────────────┬─────┘
                                │              │
              POST /api/realtime/token      WebRTC SDP
                  + JWT                    + audio tracks
                                │              │
                                ▼              ▼
            ┌────────────────────────┐    ┌────────────────────┐
            │   BACKEND (FastAPI)    │    │ OpenAI Realtime    │
            │   gunicorn + uvicorn   │    │ gpt-realtime-mini  │
            │   workers              │    │  (STT+LLM+TTS)     │
            └────┬───────────────────┘    └─────────┬──────────┘
                 │                                  │
                 │  POST /api/realtime/kb-search    │
                 │ ◄────────────────────────────────┘  (data channel
                 │   tool call: search_knowledge_base)  function call)
                 │
                 ▼
        ┌─────────────────┐    ┌─────────────────┐
        │   PostgreSQL    │    │      Redis      │
        │ (pgvector +     │    │ (slot counters, │
        │  KB chunks +    │    │  daily minutes, │
        │  users)         │    │  rate limit)    │
        └─────────────────┘    └─────────────────┘
```

**Audio never touches our server.** The browser holds a peer connection
directly with OpenAI. We only mint short-lived tokens (~1 min TTL) and
serve KB tool calls.

## 2. Why this architecture

| Concern | How we address it |
|---|---|
| Latency | OpenAI Realtime ≈ 1-2s end-to-end vs ~6-10s on the Sarvam pipeline |
| Indian language quality | gpt-realtime-mini tested on Marathi, Bengali, Hindi, Hinglish — all strong |
| Cost runaway | Per-user concurrency cap (1) + daily minute cap (10) + global ceiling (50) |
| Vendor lock-in | KB stays ours (pgvector + BM25); persona is in our prompt; can re-host the audio stack later |
| Auth | Every realtime endpoint behind JWT; ephemeral tokens prevent OPENAI_API_KEY leak |
| Observability | Structured logs to UTF-8 file + stdout; `/health` for orchestration |

## 3. Prerequisites

- Docker + Docker Compose
- An OpenAI API key with Realtime access
- Python 3.11+ (for local dev without Docker)
- Node 20+ (for local dev without Docker)

## 4. Environment

Copy `backend/.env.example` to `backend/.env` and fill in:

```env
OPENAI_API_KEY=sk-...your-key-here
JWT_SECRET=generate_a_long_random_string
ENVIRONMENT=development
LOG_LEVEL=INFO
```

**`.env` must be UTF-8 without BOM.** Windows editors can re-introduce BOMs;
the boot fail-fast check + the `utf-8-sig` config guard catch this.

## 5. Run with Docker (recommended for prod-like local)

```bash
docker compose up -d --build
docker compose logs -f backend
```

Services:
- Backend: http://localhost:8000 (docs at `/docs`)
- Frontend: http://localhost:3000
- Postgres: 5433 (host) → 5432 (container)
- Redis: 7379 (host) → 6379 (container)

Backend runs gunicorn with 4 uvicorn workers by default. Override with
`GUNICORN_WORKERS=N` in compose env.

## 6. Local dev (without Docker)

```bash
# Postgres + Redis only via compose
docker compose up -d postgres redis

# Backend
cd voice-agent/backend
pip install -e .
.\start.ps1                 # Windows PowerShell
# or:  uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Frontend
cd voice-agent/frontend
npm install
npm run dev
```

## 7. Production capacity tuning

| Setting | Where | Default | Notes |
|---|---|---|---|
| Gunicorn workers | `GUNICORN_WORKERS` env | 2*CPU+1 | One worker per CPU is the safe upper bound |
| Per-user concurrent realtime | `max_concurrent_realtime_per_user` (config.py) | 1 | Raise behind a feature flag for VIPs |
| Global concurrent realtime | `max_global_concurrent_realtime` | 50 | Hard ceiling on simultaneous OpenAI sessions |
| Daily minute cap per user | `daily_minute_cap_per_user` | 10 | At ~$0.15/min ≈ $1.50/user/day max |
| Worker recycle | `GUNICORN_MAX_REQUESTS` | 1000 | Defends against slow memory leaks |
| Health check interval | Dockerfile `HEALTHCHECK` | 30s | Tune for your load balancer |

## 8. Key files at a glance

```
voice-agent/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── auth.py             # JWT register/login/refresh
│   │   │   └── realtime.py         # token mint, KB search, session-end (PRODUCTION)
│   │   ├── core/
│   │   │   ├── kb_retriever.py     # hybrid pgvector + BM25 retrieval
│   │   │   ├── kb_embedder.py      # bge-m3 embedding into pgvector
│   │   │   └── rate_limit.py       # per-user request rate limiting
│   │   ├── memory/
│   │   │   ├── redis_client.py
│   │   │   └── session.py          # slot counters + daily minute counter
│   │   ├── db/postgres.py          # SQLAlchemy + pgvector
│   │   ├── config.py               # pydantic-settings + missing-key fail-fast
│   │   ├── exceptions.py           # SessionError, RateLimitError, AuthError
│   │   ├── logger.py               # structlog → stdout + UTF-8 file
│   │   ├── middleware.py           # request id, logging, error handler, CORS
│   │   └── main.py                 # FastAPI app factory
│   ├── Dockerfile                  # multi-stage, non-root, healthcheck
│   ├── gunicorn_conf.py            # production process manager config
│   ├── pyproject.toml
│   └── start.ps1                   # local dev launcher
└── frontend/
    ├── src/
    │   ├── app/page.tsx            # Realtime UI (orb, voice picker, transcripts)
    │   ├── components/
    │   │   └── ParticleOrb.tsx     # Three.js particle sphere
    │   └── lib/
    │       ├── types.ts            # OrbState, Turn
    │       └── sounds.ts           # UI sound effects
    └── Dockerfile                  # 3-stage build → minimal runtime
```

## 9. Adding to the knowledge base

The KB lives at `treefeni/identityy_knowledge_base.md`. Edit it, then
restart the backend — it hashes the file content and re-embeds only when
changed. Each `## SECTION N: ...` becomes its own group; subsections
(`### ...`) are split into chunks. The retriever pre-warms on startup
(`embed_query("warmup")`) so the first user query doesn't pay cold-start cost.

## 10. Operational runbook

**"Realtime not working / 502 on /token"**
- Check backend logs for `openai_session_http_error` — the body preview shows OpenAI's exact error
- Validate `OPENAI_API_KEY` with: `python -c "from app.config import get_settings; print(get_settings().openai_api_key[:10])"`
- Confirm the key has Realtime API access on your OpenAI account

**"User locked out — keeps getting 'already have active session'"**
- Slots are in Redis. Inspect: `redis-cli KEYS "rt:slots:*"`
- Manual reset: `redis-cli DEL "rt:slots:user:<uid>" "rt:slots:global"`

**"Daily cap hit too early"**
- Check: `redis-cli GET "rt:minutes:<uid>:$(date -u +%Y-%m-%d)"`
- Counter rolls automatically at UTC midnight; raise `daily_minute_cap_per_user` if needed

**"Backend crashes on boot with 'missing required keys'"**
- The fail-fast guard saved you from a silent runtime failure. Set `OPENAI_API_KEY` in `backend/.env`.
- Check the file is UTF-8 without BOM: `python -c "from pathlib import Path; print(repr(Path('backend/.env').read_bytes()[:20]))"`

## 11. Cost monitoring

OpenAI charges per audio token. With current caps:
- Per user max: ~10 min/day × $0.15/min ≈ **$1.50/user/day**
- Global max: 50 concurrent × 60 min × $0.15 ≈ **$450/hour worst case**

Set up an OpenAI usage alert at 80% of your monthly budget. The
`realtime_session_ended` log line records minutes per session for
post-hoc cost reconciliation.

## 12. Migration notes (Sarvam → OpenAI Realtime)

- Removed: `app/core/{stt,tts,vad,llm,agent,interrupt}.py`, `app/api/voice.py`, frontend hooks (`useAudioCapture`, `useAudioPlayer`, `useVoiceWebSocket`), components only used by the old WS pipeline.
- Replaced: `app/api/realtime_test.py` (test rig) → `app/api/realtime.py` (production-grade with auth, rate limit, slot tracking, daily caps).
- Kept: KB retriever, KB embedder, JWT auth, rate limit module, Postgres + Redis infra.
- Single-page UI: orb-centric design preserved; voice picker added below the orb (only enabled when idle); model is fixed to `gpt-realtime-mini` (not user-selectable).

## 13. Future hardening (not blocking initial deploy)

1. Prometheus metrics on `/metrics` (request counts, slot saturation, daily minutes used)
2. OpenTelemetry tracing across the realtime → kb-search → session-end span
3. Per-IP rate limit at edge (nginx or Cloudflare) to defend against bot mints
4. Managed Redis with HA (Upstash / ElastiCache) — current single-node Redis is the SPOF
5. Multi-region OpenAI: detect user region, mint tokens against the closest endpoint when OpenAI exposes regional endpoints
6. Cost-tracking dashboard reading `realtime_session_ended` log lines
7. Graceful degrade: if OpenAI returns 5xx, surface a friendly UI message instead of generic 502
