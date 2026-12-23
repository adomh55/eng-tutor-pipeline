"""فهرسة واسترجاع هجين: Dense Embeddings + BM25 + RRF + Reranker."""

from importlib import import_module
from typing import Any

_EXPORTS = {'HybridRetriever': 'hybrid_retriever', 'RetrievalResult': 'hybrid_retriever', 'build_bm25_index': 'hybrid_retriever', 'format_context': 'hybrid_retriever', 'reciprocal_rank_fusion': 'hybrid_retriever', 'tokenize_for_bm25': 'hybrid_retriever'}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """استيراد كسول: لا تُحمَّل الوحدة إلا عند طلب أحد أسمائها."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{target}"), name)
    globals()[name] = value
    return value
