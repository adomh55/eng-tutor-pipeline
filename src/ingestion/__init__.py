"""الاستخراج من PDF: نصوص + معادلات LaTeX + رسوم، وتقطيع دلالي مع Metadata."""

from importlib import import_module
from typing import Any

_EXPORTS = {'ChunkRecord': 'pdf_ingest', 'classify_content_type': 'pdf_ingest', 'extract_chapter': 'pdf_ingest', 'ingest_pdfs': 'pdf_ingest', 'normalize_math_to_latex': 'pdf_ingest', 'semantic_chunk_page': 'pdf_ingest'}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """استيراد كسول: لا تُحمَّل الوحدة إلا عند طلب أحد أسمائها."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{target}"), name)
    globals()[name] = value
    return value
