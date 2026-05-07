"""
KB Retriever — hybrid semantic + BM25 retrieval from pgvector.

Per-query flow (target: <40ms total):
  1. Embed query with multilingual-e5-small  (~10ms, thread pool)
  2. Cosine search via pgvector HNSW index   (~5ms, asyncpg)
  3. Re-rank top-20 candidates with BM25     (~1ms, in-memory index)
  4. Return top-3 chunks assembled as context string

BM25 handles exact brand names ("iSwap", "Aindra") that semantic search
sometimes under-weights. Semantic handles paraphrases and Hindi queries.
Combining both gives best-of-both-worlds accuracy.

High-load notes:
  - Embedding runs in a dedicated thread pool (non-blocking)
  - pgvector HNSW search is O(log n) — stays fast at 1000+ chunks
  - BM25 index is built in RAM at startup (~1ms), never hits disk
  - No external services beyond Postgres — works even if Groq/Sarvam are down
"""

import re
import time
from typing import TypedDict

from rank_bm25 import BM25Okapi
from sqlalchemy import text

from app.core.kb_embedder import embed_query
from app.db.postgres import _get_engine
from app.logger import get_logger

logger = get_logger(__name__)

# Number of candidates fetched from pgvector before BM25 re-ranking.
# Bumped from 20 -> 40 because the KB now includes per-question FAQ chunks
# that may not always rank in the dense top-20 even when keyword-relevant.
# At <500 chunks the extra cost is negligible.
_SEMANTIC_CANDIDATES = 40
_FINAL_TOP_K = 3          # chunks sent to LLM
_SEMANTIC_WEIGHT = 0.70   # cosine similarity contribution
_BM25_WEIGHT = 0.30       # keyword score contribution

# Tokenizer: lowercase, strip punctuation, drop 1-char tokens and stopwords.
# Punctuation stripping fixes "ceo?" not matching "ceo" — a real bug in the
# old query.lower().split() approach that silently halved BM25 recall on
# question-form queries.
_TOKEN_RE = re.compile(r"[a-z0-9ऀ-ॿ]+")  # ascii + Devanagari
_STOPWORDS: frozenset[str] = frozenset([
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "as",
    "and", "or", "but", "if", "then", "so", "do", "does", "did",
    "i", "me", "my", "we", "us", "our", "you", "your", "he", "she", "it",
    "this", "that", "these", "those", "what", "who", "how", "where", "when",
    "can", "could", "would", "should", "will", "shall", "may", "might",
    "kya", "hai", "ke", "ki", "ka", "ko", "se", "mein", "main", "aap", "tum",
])


def _tokenize(s: str) -> list[str]:
    """Lowercase + extract alphanumeric/Devanagari tokens, drop stopwords."""
    return [t for t in _TOKEN_RE.findall(s.lower()) if t not in _STOPWORDS and len(t) > 1]


# Defensive: any chunk surfaced with a [TBD] marker is demoted aggressively.
# The new KB has zero TBDs, but if a future edit reintroduces them we don't
# want them reaching the LLM as authoritative answers.
_TBD_PATTERN = re.compile(r"\[\s*tbd\b", re.IGNORECASE)
_TBD_PENALTY = 0.5  # multiply final score by this if chunk contains [TBD]

# Always appended so the agent can always escalate to human support
_CONTACT_BLURB = (
    "\n\nFor anything not answered above, users can contact our support team "
    "at support@treefe.com or call 98330 00753."
)

# Identity questions always route to section -1 (Aarav persona / agent identity)
# regardless of semantic similarity scores.
_IDENTITY_KEYWORDS: frozenset[str] = frozenset([
    "tum kaun", "kaun ho", "who are you", "apne baare",
    "aap kaun", "your name", "tumhara naam", "aapka naam",
    "introduce yourself", "kya kar sakte", "what can you do",
    "aarav kaun", "voice assistant", "tum kya kar",
])


def _is_identity_query(query: str) -> bool:
    q = query.lower()
    return any(kw in q for kw in _IDENTITY_KEYWORDS)


class _Chunk(TypedDict):
    chunk_id: str
    section_id: int
    section_name: str
    chunk_type: str
    content: str
    score: float


class KBRetriever:
    """
    Singleton retriever that holds the BM25 index in memory and
    performs hybrid search on each incoming query.
    """

    def __init__(self) -> None:
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[str] = []       # parallel to BM25 corpus
        self._bm25_scores_map: dict[str, float] = {}

    async def build_bm25_index(self) -> None:
        """
        Load all chunk texts from pgvector and build the in-memory BM25 index.

        Called once at startup after embed_kb_if_changed().
        Safe to call again if KB was re-embedded (rebuilds index).
        """
        engine = _get_engine()
        try:
            async with engine.connect() as conn:
                rows = await conn.execute(
                    text("SELECT chunk_id, content FROM kb_chunks ORDER BY chunk_id")
                )
                results = rows.fetchall()

            ids = [r[0] for r in results]
            texts = [r[1] for r in results]
            tokenized = [_tokenize(t) for t in texts]

            self._bm25_ids = ids
            self._bm25 = BM25Okapi(tokenized)

            logger.info("bm25_index_built", chunks=len(ids))
        except Exception as exc:
            logger.warning("bm25_index_build_failed_semantic_only", error=str(exc))
            self._bm25 = None

    async def _get_identity_chunks(self) -> str:
        """Directly fetch section -1 (agent identity) chunks from the DB."""
        engine = _get_engine()
        try:
            async with engine.connect() as conn:
                rows = await conn.execute(
                    text(
                        "SELECT content FROM kb_chunks "
                        "WHERE section_id = -1 ORDER BY chunk_id LIMIT 3"
                    )
                )
                chunks = [r[0] for r in rows.fetchall()]
            return "\n\n---\n\n".join(chunks) if chunks else ""
        except Exception:
            return ""

    async def get_context(self, query: str) -> str:
        """
        Return the assembled LLM context string for a user query.

        Falls back to contact blurb only if DB is unavailable.
        Identity questions always bypass vector search and return section -1 directly.
        """
        t0 = time.perf_counter()

        # Identity shortcut — always answer "who are you" from the agent identity section
        if _is_identity_query(query):
            identity_ctx = await self._get_identity_chunks()
            if identity_ctx:
                logger.info("kb_identity_shortcut_used", query_preview=query[:60])
                return identity_ctx + _CONTACT_BLURB

        try:
            # 1. Embed query
            query_vec = await embed_query(query)

            # 2. pgvector cosine search → top-20 candidates
            candidates = await self._vector_search(query_vec)

            # 3. Hybrid re-rank if BM25 index is ready
            if self._bm25 and candidates:
                candidates = self._hybrid_rerank(query, candidates)

            top = candidates[:_FINAL_TOP_K]

            # 4. Assemble context
            context = "\n\n---\n\n".join(c["content"] for c in top)
            context += _CONTACT_BLURB

            logger.info(
                "kb_retrieval_done",
                query_len=len(query),
                sections=[c["section_id"] for c in top],
                chunk_types=[c["chunk_type"] for c in top],
                top_scores=[round(c["score"], 3) for c in top],
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )
            return context

        except Exception as exc:
            logger.error(
                "kb_retrieval_failed",
                error=str(exc),
                query_preview=query[:60],
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )
            return _CONTACT_BLURB

    async def _vector_search(self, query_vec: list[float]) -> list[_Chunk]:
        """Cosine similarity search using pgvector HNSW index."""
        engine = _get_engine()
        async with engine.connect() as conn:
            rows = await conn.execute(
                text("""
                    SELECT chunk_id, section_id, section_name, chunk_type, content,
                           1 - (embedding <=> CAST(:vec AS vector)) AS similarity
                    FROM kb_chunks
                    ORDER BY embedding <=> CAST(:vec AS vector)
                    LIMIT :k
                """),
                {"vec": str(query_vec), "k": _SEMANTIC_CANDIDATES},
            )
            return [
                _Chunk(
                    chunk_id=r[0],
                    section_id=r[1],
                    section_name=r[2],
                    chunk_type=r[3],
                    content=r[4],
                    score=float(r[5]),
                )
                for r in rows.fetchall()
            ]

    def _hybrid_rerank(self, query: str, candidates: list[_Chunk]) -> list[_Chunk]:
        """
        Re-rank semantic candidates by combining cosine + BM25 scores,
        with a defensive penalty on any chunk that still contains [TBD].

        BM25 is computed over the full corpus but we only re-rank the
        pgvector top-K, so this is always fast regardless of KB size.
        """
        tokens = _tokenize(query)
        raw_bm25 = self._bm25.get_scores(tokens)                         # full corpus scores
        id_to_bm25: dict[str, float] = dict(zip(self._bm25_ids, raw_bm25))

        # Normalise BM25 to [0, 1] using the max across the full corpus
        max_bm25 = max(raw_bm25) if raw_bm25.max() > 0 else 1.0

        reranked: list[_Chunk] = []
        for c in candidates:
            sem = c["score"]                                               # already [0,1]
            bm25_norm = id_to_bm25.get(c["chunk_id"], 0.0) / max_bm25
            final = _SEMANTIC_WEIGHT * sem + _BM25_WEIGHT * bm25_norm
            if _TBD_PATTERN.search(c["content"]):
                final *= _TBD_PENALTY
            reranked.append({**c, "score": final})

        reranked.sort(key=lambda x: x["score"], reverse=True)
        return reranked


# ── Singleton ─────────────────────────────────────────────────────────────────

_retriever: KBRetriever | None = None


def get_retriever() -> KBRetriever:
    """Get or create the module-level retriever singleton."""
    global _retriever
    if _retriever is None:
        _retriever = KBRetriever()
    return _retriever
