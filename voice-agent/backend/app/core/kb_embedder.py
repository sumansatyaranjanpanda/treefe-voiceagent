"""
KB Embedder — chunks the knowledge base and stores embeddings in pgvector.

Runs at startup:
  1. Parse KB markdown into focused semantic chunks (one concept per chunk)
  2. Embed each chunk with BGE-M3 (Hindi + English + Hinglish)
  3. Upsert into kb_chunks table in PostgreSQL with HNSW index

Re-embeds only when KB file content, embedding model, or vector dimensions change.
Embedding model is loaded once at startup and reused for query-time retrieval.

Model choice: BAAI/bge-m3
  - Strong multilingual retrieval for Hindi, English, and Hinglish
  - 1024-dim dense vectors
  - Better recall than multilingual-e5-small, but slower and heavier
"""

import asyncio
import hashlib
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import text

from app.config import get_settings
from app.db.postgres import _get_engine
from app.logger import get_logger

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = get_logger(__name__)

_MODEL_NAME = "BAAI/bge-m3"
EMBED_DIM = 1024

_model: "SentenceTransformer | None" = None
# 2 workers: embedding is CPU-bound; more workers starve the async event loop
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="kb_embed")


def get_embed_model() -> "SentenceTransformer":
    """Load or return the cached embedding model (singleton)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        logger.info("loading_embedding_model", model=_MODEL_NAME)
        t0 = time.perf_counter()
        _model = SentenceTransformer(_MODEL_NAME)
        logger.info(
            "embedding_model_loaded",
            model=_MODEL_NAME,
            dims=EMBED_DIM,
            load_ms=round((time.perf_counter() - t0) * 1000, 1),
        )
    return _model


# ── KB Parsing ────────────────────────────────────────────────────────────────

class KBChunk(NamedTuple):
    chunk_id: str
    section_id: int
    section_name: str
    chunk_type: str   # company | overview | howto | feature | limits | issue | faq
    text: str


_SECTION_RE = re.compile(
    r"^##\s+(?:[^\w\s]+\s+)?SECTION\s+(-?\d+)[:\s]+(.+)$",
    re.MULTILINE | re.IGNORECASE,
)
_SUBSECTION_RE = re.compile(r"^###\s+(.+)$", re.MULTILINE)

_CHUNK_TYPE_MAP: dict[str, str] = {
    "what is it": "overview",
    "how to get started": "howto",
    "key features": "feature",
    "limits and specifications": "limits",
    "common issues and how to fix them": "issue",
    "frequently asked questions": "faq",
}

# Subsections where each paragraph is its own chunk (fine-grained retrieval)
_PARAGRAPH_LEVEL = {"feature", "issue", "faq"}


def _split_paragraphs(text: str, min_chars: int = 80) -> list[str]:
    """Split by blank lines; merge tiny fragments into previous paragraph."""
    parts = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    out: list[str] = []
    buf = ""
    for p in parts:
        buf = (buf + "\n\n" + p).strip() if buf else p
        if len(buf) >= min_chars:
            out.append(buf)
            buf = ""
    if buf:
        out.append(buf)
    return out


def _slugify(value: str, max_len: int = 32) -> str:
    """Return a compact ASCII-ish slug suitable for stable chunk IDs."""
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return (slug or "section")[:max_len].strip("_") or "section"


def parse_kb_chunks(kb_text: str) -> list[KBChunk]:
    """
    Parse KB markdown into a flat list of semantic chunks.

    Strategy:
      - Text before the first ## SECTION → one company chunk
      - Each ## SECTION → parsed by ### subsections
      - overview / howto / limits  → one chunk each (already focused)
      - feature / issue / faq      → one chunk per paragraph (fine-grained)
    """
    chunks: list[KBChunk] = []
    section_matches = list(_SECTION_RE.finditer(kb_text))

    # Global header (company / persona) before first section
    if section_matches:
        global_text = kb_text[: section_matches[0].start()].strip()
        if global_text:
            chunks.append(KBChunk(
                chunk_id="0_company",
                section_id=0,
                section_name="Company Overview",
                chunk_type="company",
                text=f"Company Overview — {global_text}",
            ))

    for i, sec_match in enumerate(section_matches):
        sec_id = int(sec_match.group(1))
        sec_name = sec_match.group(2).strip()
        sec_start = sec_match.start()
        sec_end = (
            section_matches[i + 1].start()
            if i + 1 < len(section_matches)
            else len(kb_text)
        )
        sec_text = kb_text[sec_start:sec_end]

        sub_matches = list(_SUBSECTION_RE.finditer(sec_text))

        if not sub_matches:
            # No subsections — treat entire section as one overview chunk
            clean = sec_text.strip()
            if clean:
                chunks.append(KBChunk(
                    chunk_id=f"{sec_id}_full",
                    section_id=sec_id,
                    section_name=sec_name,
                    chunk_type="overview",
                    text=f"{sec_name} — {clean}",
                ))
            continue

        seen_ids: dict[str, int] = {}

        def _unique_chunk_id(base: str) -> str:
            count = seen_ids.get(base, 0)
            seen_ids[base] = count + 1
            if count == 0:
                return base
            return f"{base}_{count + 1}"

        for j, sub in enumerate(sub_matches):
            sub_title = sub.group(1).strip()
            sub_start = sub.start()
            sub_end = (
                sub_matches[j + 1].start()
                if j + 1 < len(sub_matches)
                else len(sec_text)
            )
            sub_text = sec_text[sub_start:sub_end].strip()
            chunk_type = _CHUNK_TYPE_MAP.get(sub_title.lower(), "general")
            sub_slug = _slugify(sub_title)

            if chunk_type in _PARAGRAPH_LEVEL:
                for k, para in enumerate(_split_paragraphs(sub_text)):
                    base_id = f"{sec_id}_{chunk_type}_{sub_slug}_{k}"
                    chunks.append(KBChunk(
                        chunk_id=_unique_chunk_id(base_id),
                        section_id=sec_id,
                        section_name=sec_name,
                        chunk_type=chunk_type,
                        text=f"{sec_name} — {para}",
                    ))
            else:
                base_id = f"{sec_id}_{chunk_type}_{sub_slug}"
                chunks.append(KBChunk(
                    chunk_id=_unique_chunk_id(base_id),
                    section_id=sec_id,
                    section_name=sec_name,
                    chunk_type=chunk_type,
                    text=f"{sec_name} — {sub_text}",
                ))

    logger.info("kb_parsed", total_chunks=len(chunks))
    return chunks


# ── Embedding helpers ─────────────────────────────────────────────────────────

async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed passage texts. Runs in thread pool; never blocks event loop."""
    model = get_embed_model()
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(
        _executor,
        lambda: model.encode(texts, normalize_embeddings=True).tolist(),
    )
    return result


async def embed_query(query: str) -> list[float]:
    """Embed a single user query."""
    model = get_embed_model()
    loop = asyncio.get_running_loop()
    vec = await loop.run_in_executor(
        _executor,
        lambda: model.encode(query, normalize_embeddings=True).tolist(),
    )
    return vec


# ── DB setup + upsert ─────────────────────────────────────────────────────────

_DDL_EXTENSION = "CREATE EXTENSION IF NOT EXISTS vector"

_DDL_CHUNKS = f"""
CREATE TABLE IF NOT EXISTS kb_chunks (
    chunk_id    VARCHAR(80)  PRIMARY KEY,
    section_id  INTEGER      NOT NULL,
    section_name VARCHAR(120) NOT NULL,
    chunk_type  VARCHAR(20)  NOT NULL,
    content     TEXT         NOT NULL,
    embedding   vector({EMBED_DIM})
)
"""

_DDL_META = """
CREATE TABLE IF NOT EXISTS kb_meta (
    key   VARCHAR(40) PRIMARY KEY,
    value TEXT        NOT NULL
)
"""

_DDL_HNSW = """
CREATE INDEX IF NOT EXISTS kb_chunks_hnsw
ON kb_chunks USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64)
"""


def _file_hash(text: str) -> str:
    payload = f"{_MODEL_NAME}:{EMBED_DIM}:{text}"
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


async def embed_kb_if_changed() -> int:
    """
    Embed the KB into pgvector, skipping if content is unchanged.

    Returns the number of chunks upserted (0 = skipped / no KB file).
    """
    settings = get_settings()
    kb_path = Path(settings.kb_file_path)

    try:
        kb_text = kb_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        logger.warning("kb_file_not_found", path=str(kb_path))
        return 0
    except Exception as exc:
        logger.error("kb_file_read_error", path=str(kb_path), error=str(exc))
        return 0

    current_hash = _file_hash(kb_text)
    engine = _get_engine()

    async with engine.begin() as conn:
        await conn.execute(text(_DDL_EXTENSION))
        await conn.execute(text(_DDL_META))

        meta_rows = await conn.execute(
            text("SELECT key, value FROM kb_meta WHERE key IN ('kb_hash', 'embedding_model', 'embedding_dim')")
        )
        meta = {row[0]: row[1] for row in meta_rows.fetchall()}
        stored_hash = meta.get("kb_hash")
        stored_model = meta.get("embedding_model")
        stored_dim = meta.get("embedding_dim")

        model_changed = stored_model != _MODEL_NAME or stored_dim != str(EMBED_DIM)
        if model_changed:
            logger.info(
                "kb_embedding_model_changed_recreating_table",
                old_model=stored_model,
                new_model=_MODEL_NAME,
                old_dim=stored_dim,
                new_dim=EMBED_DIM,
            )
            await conn.execute(text("DROP TABLE IF EXISTS kb_chunks"))
            stored_hash = None

        await conn.execute(text(_DDL_CHUNKS))

        if stored_hash == current_hash:
            logger.info("kb_unchanged_skipping_embed", hash=current_hash)
            return 0

        logger.info(
            "kb_changed_reembedding",
            old_hash=stored_hash,
            new_hash=current_hash,
        )

        chunks = parse_kb_chunks(kb_text)

        t0 = time.perf_counter()
        embeddings = await embed_texts([c.text for c in chunks])
        embed_ms = round((time.perf_counter() - t0) * 1000, 1)
        logger.info("kb_embedded", chunks=len(chunks), embed_ms=embed_ms)

        # Full replace — simpler than incremental diff for this KB size
        await conn.execute(text("DELETE FROM kb_chunks"))
        for chunk, emb in zip(chunks, embeddings):
            await conn.execute(
                text("""
                    INSERT INTO kb_chunks
                        (chunk_id, section_id, section_name, chunk_type, content, embedding)
                    VALUES
                        (:cid, :sid, :sname, :ctype, :content, CAST(:emb AS vector))
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        section_id = EXCLUDED.section_id,
                        section_name = EXCLUDED.section_name,
                        chunk_type = EXCLUDED.chunk_type,
                        content = EXCLUDED.content,
                        embedding = EXCLUDED.embedding
                """),
                {
                    "cid": chunk.chunk_id,
                    "sid": chunk.section_id,
                    "sname": chunk.section_name,
                    "ctype": chunk.chunk_type,
                    "content": chunk.text,
                    "emb": str(emb),
                },
            )

        await conn.execute(text(_DDL_HNSW))

        await conn.execute(
            text("""
                INSERT INTO kb_meta (key, value) VALUES ('kb_hash', :h)
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
            """),
            {"h": current_hash},
        )
        await conn.execute(
            text("""
                INSERT INTO kb_meta (key, value)
                VALUES ('embedding_model', :model), ('embedding_dim', :dim)
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
            """),
            {"model": _MODEL_NAME, "dim": str(EMBED_DIM)},
        )

    logger.info("kb_embed_complete", chunks=len(chunks), embed_ms=embed_ms)
    return len(chunks)
