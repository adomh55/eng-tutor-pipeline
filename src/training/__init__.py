"""توليد بيانات الضبط الدقيق (JSONL) والتحقق من صيغتها، وسكريبت التدريب."""

from importlib import import_module
from typing import Any

_EXPORTS = {'REQUIRED_OUTPUT_SECTIONS': 'dataset_builder', 'build_dataset_from_chunks': 'dataset_builder', 'build_record_from_chunk': 'dataset_builder', 'validate_jsonl_record': 'dataset_builder', 'format_record': 'train_qlora', 'load_jsonl': 'train_qlora', 'plan_training': 'train_qlora', 'train_qlora': 'train_qlora'}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """استيراد كسول: لا تُحمَّل الوحدة إلا عند طلب أحد أسمائها."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{target}"), name)
    globals()[name] = value
    return value
