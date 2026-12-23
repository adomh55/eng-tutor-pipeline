"""محرك التحقق الرياضي: SymPy + NumPy + وحدات SI."""

from importlib import import_module
from typing import Any

_EXPORTS = {'SI_BASE_UNITS': 'math_verifier', 'MathVerifier': 'math_verifier', 'UnitParseError': 'math_verifier', 'VerificationResult': 'math_verifier', 'parse_unit': 'math_verifier'}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """استيراد كسول: لا تُحمَّل الوحدة إلا عند طلب أحد أسمائها."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{target}"), name)
    globals()[name] = value
    return value
