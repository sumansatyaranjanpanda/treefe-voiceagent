# Voice Agent — Project Config

## Architecture (production)
**OpenAI Realtime (gpt-realtime-mini)** for STT+LLM+TTS bundled. Backend is thin: auth, ephemeral token mint, KB tool bridge, usage caps. Audio flows browser ↔ OpenAI directly via WebRTC; we never proxy it.

```
Browser ─POST /api/realtime/token─→ Backend → ephemeral OpenAI client_secret
Browser ↔ OpenAI Realtime (WebRTC: audio + tool data channel)
        └ tool call → POST /api/realtime/kb-search → KB context
Browser ─POST /api/realtime/session-end─→ Backend (records minutes used)
```

## Stack
FastAPI (gunicorn + uvicorn workers) · PostgreSQL/pgvector · Redis · Next.js 14 · Three.js (orb) · OpenAI Realtime API

## Code Standards
- Every function: structured logging + try/except + docstring where non-obvious
- Every external call: tenacity retry with bounded wait; 4xx surface immediately, only retry transient (timeout, ConnectError)
- Every endpoint: JWT-protected via `Depends(get_current_user)`
- No hardcoded secrets — env/config only (.env must be UTF-8 *without* BOM)
- No SQL f-strings — parameterized queries only
- Production usage caps enforced at endpoint boundary, not in client code

## Key Patterns
- Config: `app/config.py` pydantic-settings + `@lru_cache`; fail-fast on missing required keys at boot
- Realtime: `app/api/realtime.py` — JWT-protected, rate-limited, daily-minute capped
- KB retrieval: `app/core/kb_retriever.py` — bge-m3 dense (70%) + BM25 (30%) hybrid over pgvector HNSW
- Sessions: `app/memory/session.py` — Redis-backed slot counters (per-user + global), daily minute counter rolls at UTC midnight
- Logging: `app/logger.py` — structlog with stdout (colored) + file (UTF-8) handlers
- Auth: JWT access 15min / refresh 7d, `get_current_user()` FastAPI dependency

## Production Deployment
- `docker-compose up` → postgres + redis + backend (gunicorn 4 workers) + frontend
- Backend healthcheck on `/health` (returns 503 if Redis or Postgres are down)
- Tune workers via `GUNICORN_WORKERS` env var
- Logs land in `backend/logs/backend.log` (UTF-8 plain text)

## Quick Reference
| Service | Port | URL |
|---------|------|-----|
| Backend | 8000 | http://localhost:8000/docs |
| Frontend | 3000 | http://localhost:3000 |
| Redis | 7379 (local) / 6379 (docker) | — |
| PostgreSQL | 5433 | — |

OpenAI Realtime: `POST https://api.openai.com/v1/realtime/client_secrets` (token mint), `POST https://api.openai.com/v1/realtime/calls` (SDP exchange — browser-side)
Languages supported by gpt-realtime-mini: Hindi, English, Hinglish, Bengali, Marathi, Kannada, Tamil, Telugu, Gujarati, Punjabi, Malayalam.
Voices: alloy, echo, shimmer, coral, verse, ballad, ash, sage, marin, cedar.

## Build Guide
Full step-by-step setup: see `BUILDGUIDE.md`.

## When debugging
- Backend logs: `voice-agent/backend/logs/backend.log`
- Health: `curl http://localhost:8000/health`
- Slot state: `redis-cli KEYS "rt:slots:*"`

## Migration history
The Sarvam-pipeline architecture lives on the `main` branch. The OpenAI Realtime migration is on `openai-realtime-mini`. Sarvam was 6-10s end-to-end; Realtime is ~1-2s. Trade-off: ~10-20x cost increase. Decision logged in BUILDGUIDE.md.
