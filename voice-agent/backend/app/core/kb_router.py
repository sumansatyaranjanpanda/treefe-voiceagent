"""
KB Router — backwards-compatible shim over the new RAG retriever.

llm.py calls:
    router = get_kb_router()
    kb_chunk = await router.get_context_for_query(query)

This shim keeps that interface unchanged while routing all calls to
the hybrid pgvector + BM25 retriever instead of the old keyword index.

The old keyword index and LLM classifier are fully replaced.
No keyword list to maintain. No first-match-wins bug. No stale coverage gaps.
"""

from app.core.kb_retriever import get_retriever
from app.logger import get_logger

logger = get_logger(__name__)


class _KBRouterShim:
    """Drop-in replacement that delegates to KBRetriever."""

    async def get_context_for_query(self, query: str) -> str:
        return await get_retriever().get_context(query)


_shim = _KBRouterShim()


def get_kb_router(kb_text: str | None = None) -> _KBRouterShim:
    """
    Return the router shim.

    kb_text is accepted for backwards-compatibility but ignored —
    the RAG pipeline reads the KB from pgvector, not from a string.
    """
    return _shim
