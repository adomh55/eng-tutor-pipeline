"""محرك التحقق الرياضي والعددي والوحدات.

يغطي:
* المشتقات والتكاملات (تحقق رمزي مع فحص عددي احتياطي).
* تبسيط ومقارنة طرفي الإثبات (identities).
* تحويلات لابلاس وفورييه.
* التحقق العددي عند قيم اختبارية عشوائية ثابتة البذرة.
* فحص وحدات SI مع دعم تعبيرات مركبة مثل ``kg*m/s**2``.

التشغيل للتجربة:
    python -m src.verifier.math_verifier --demo
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import sympy as sp
from sympy.integrals.transforms import fourier_transform, laplace_transform
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from src.config_loader import cfg_get, load_config

logger = logging.getLogger(__name__)

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

#: جدول الوحدات: كل وحدة تُعبَّر عنها بأبعاد أساسية (L, M, T, I, Theta, N, J).
SI_BASE_UNITS: Dict[str, Dict[str, int]] = {
    # الوحدات الأساسية
    "m": {"L": 1},
    "kg": {"M": 1},
    "s": {"T": 1},
    "A": {"I": 1},
    "K": {"Theta": 1},
    "mol": {"N": 1},
    "cd": {"J": 1},
    # وحدات مشتقة شائعة في الهندسة
    "Hz": {"T": -1},
    "N": {"M": 1, "L": 1, "T": -2},
    "Pa": {"M": 1, "L": -1, "T": -2},
    "J": {"M": 1, "L": 2, "T": -2},
    "W": {"M": 1, "L": 2, "T": -3},
    "C": {"T": 1, "I": 1},
    "V": {"M": 1, "L": 2, "T": -3, "I": -1},
    "F": {"M": -1, "L": -2, "T": 4, "I": 2},
    "ohm": {"M": 1, "L": 2, "T": -3, "I": -2},
    "S": {"M": -1, "L": -2, "T": 3, "I": 2},
    "Wb": {"M": 1, "L": 2, "T": -2, "I": -1},
    "T": {"M": 1, "T": -2, "I": -1},
    "H": {"M": 1, "L": 2, "T": -2, "I": -2},
    "rad": {},
    "sr": {},
    "dimensionless": {},
}

#: أسماء بديلة تُطبَّع قبل التحليل.
UNIT_ALIASES: Dict[str, str] = {
    "Ω": "ohm",
    "Ohm": "ohm",
    "ohms": "ohm",
    "sec": "s",
    "secs": "s",
    "second": "s",
    "kgm": "kg*m",
    "1": "dimensionless",
}

_UNIT_TOKEN_RE = re.compile(
    r"\s*(?:(?P<name>[A-Za-zµ][A-Za-z_]*)|(?P<num>-?\d+)|(?P<op>\*\*|\^|\*|/|\(|\)))"
)


class UnitParseError(ValueError):
    """تعبير وحدة غير صالح أو وحدة غير معروفة."""


def _normalize_unit_expr(expr: str) -> str:
    text = expr.strip()
    for alias, canonical in UNIT_ALIASES.items():
        text = text.replace(alias, canonical)
    return text.replace(" ", "")


def _tokenize_unit(expr: str) -> List[tuple[str, Any]]:
    text = _normalize_unit_expr(expr)
    if not text:
        raise UnitParseError("تعبير وحدة فارغ.")
    tokens: List[tuple[str, Any]] = []
    position = 0
    while position < len(text):
        match = _UNIT_TOKEN_RE.match(text, position)
        if not match:
            raise UnitParseError(f"رمز غير مفهوم في تعبير الوحدة: {text[position:position + 10]!r}")
        position = match.end()
        if match.group("name"):
            tokens.append(("name", match.group("name")))
        elif match.group("num"):
            tokens.append(("num", int(match.group("num"))))
        else:
            tokens.append(("op", match.group("op")))
    return tokens


def _combine(left: Dict[str, int], right: Dict[str, int], sign: int) -> Dict[str, int]:
    result = dict(left)
    for dimension, exponent in right.items():
        result[dimension] = result.get(dimension, 0) + sign * exponent
    return {key: value for key, value in result.items() if value != 0}


class _UnitParser:
    """محلّل نزولي تكراري لتعبيرات الوحدات: ``*`` و``/`` و``**`` والأقواس."""

    def __init__(self, tokens: Sequence[tuple[str, Any]]) -> None:
        self.tokens = list(tokens)
        self.position = 0

    def _peek(self) -> tuple[str, Any]:
        return self.tokens[self.position] if self.position < len(self.tokens) else ("end", None)

    def _advance(self) -> tuple[str, Any]:
        token = self._peek()
        self.position += 1
        return token

    def parse(self) -> Dict[str, int]:
        dims = self._expression()
        if self.position != len(self.tokens):
            raise UnitParseError("تعبير الوحدة يحتوي رموزاً زائدة.")
        return dims

    def _expression(self) -> Dict[str, int]:
        dims = self._term()
        while True:
            kind, value = self._peek()
            if kind == "op" and value in ("*", "/"):
                self._advance()
                dims = _combine(dims, self._term(), 1 if value == "*" else -1)
            else:
                return dims

    def _term(self) -> Dict[str, int]:
        dims = self._factor()
        kind, value = self._peek()
        if kind == "op" and value in ("**", "^"):
            self._advance()
            exp_kind, exponent = self._advance()
            if exp_kind != "num":
                raise UnitParseError("أس الوحدة يجب أن يكون عدداً صحيحاً.")
            dims = {key: value_ * exponent for key, value_ in dims.items()}
        return dims

    def _factor(self) -> Dict[str, int]:
        kind, value = self._advance()
        if kind == "op" and value == "(":
            dims = self._expression()
            close_kind, close_value = self._advance()
            if not (close_kind == "op" and close_value == ")"):
                raise UnitParseError("قوس غير مغلق في تعبير الوحدة.")
            return dims
        if kind == "name":
            if value not in SI_BASE_UNITS:
                raise UnitParseError(f"وحدة غير معروفة: {value}")
            return dict(SI_BASE_UNITS[value])
        if kind == "num":
            if value == 1:
                return {}
            raise UnitParseError(f"معامل عددي غير مسموح في الوحدة: {value}")
        raise UnitParseError(f"رمز غير متوقع في تعبير الوحدة: {value!r}")


def parse_unit(unit_expr: str) -> Dict[str, int]:
    """يحوّل تعبير وحدة إلى أبعاد أساسية، مثال: ``kg*m/s**2`` -> أبعاد النيوتن."""
    if unit_expr is None:
        raise UnitParseError("تعبير وحدة فارغ.")
    return _UnitParser(_tokenize_unit(str(unit_expr))).parse()


@dataclass
class VerificationResult:
    ok: bool
    checks: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "checks": self.checks, "errors": self.errors}


class MathVerifier:
    """واجهة التحقق التي يستدعيها الوكيل قبل اعتماد أي إجابة فيها رياضيات."""

    def __init__(self, config_path: str | None = None) -> None:
        verifier_cfg: Dict[str, Any] = {}
        seed = 42
        try:
            cfg = load_config(config_path)
            verifier_cfg = dict(cfg.get("verifier", {}) or {})
            seed = int(cfg.get("project", {}).get("seed", 42))
        except FileNotFoundError as exc:
            logger.warning("لم يتم العثور على config.yaml، سيتم استخدام القيم الافتراضية: %s", exc)
        self.samples = int(verifier_cfg.get("numerical_samples", 5))
        self.rtol = float(verifier_cfg.get("rtol", 1e-5))
        self.atol = float(verifier_cfg.get("atol", 1e-8))
        self.seed = seed

    # -- أدوات مساعدة ---------------------------------------------------
    @staticmethod
    def parse(expr_str: str) -> sp.Expr:
        """يحوّل نصاً رياضياً إلى تعبير SymPy (يقبل ``^`` و``**`` و``$``)."""
        if expr_str is None or not str(expr_str).strip():
            raise ValueError("تعبير رياضي فارغ.")
        cleaned = str(expr_str).replace("$", "").replace("^", "**").strip()
        return parse_expr(cleaned, transformations=TRANSFORMATIONS)

    @staticmethod
    def _rebind(expr: sp.Expr, symbols: Dict[str, sp.Symbol]) -> sp.Expr:
        """يستبدل الرموز العادية برموز لها نفس الاسم مع افتراضات (مثل positive/real)."""
        for name, symbol in symbols.items():
            expr = expr.subs(sp.Symbol(name), symbol)
        return expr

    def _numeric_equivalent(
        self, expr_a: sp.Expr, expr_b: sp.Expr
    ) -> Optional[bool]:
        """مقارنة عددية عند قيم اختبارية. يرجع None إذا لم تكفِ العينات."""
        symbols = sorted(expr_a.free_symbols | expr_b.free_symbols, key=lambda s: s.name)
        if not symbols:
            try:
                return bool(np.isclose(complex(expr_a), complex(expr_b), rtol=self.rtol, atol=self.atol))
            except (TypeError, ValueError):
                return None
        try:
            fn_a = sp.lambdify(symbols, expr_a, modules=["numpy"])
            fn_b = sp.lambdify(symbols, expr_b, modules=["numpy"])
        except Exception as exc:  # pragma: no cover - يعتمد على التعبير
            logger.debug("تعذر تحويل التعبير إلى دالة عددية: %s", exc)
            return None

        rng = np.random.default_rng(self.seed)
        compared = 0
        for _ in range(max(self.samples, 1)):
            values = rng.uniform(-5.0, 5.0, size=len(symbols))
            try:
                value_a = np.asarray(fn_a(*values), dtype=np.complex128)
                value_b = np.asarray(fn_b(*values), dtype=np.complex128)
            except Exception:
                continue
            if not (np.all(np.isfinite(value_a)) and np.all(np.isfinite(value_b))):
                continue
            compared += 1
            if not np.allclose(value_a, value_b, rtol=self.rtol, atol=self.atol):
                return False
        return True if compared else None

    def _symbolic_or_numeric(self, difference: sp.Expr, left: sp.Expr, right: sp.Expr) -> Dict[str, Any]:
        try:
            simplified = sp.simplify(difference)
            symbolic_equal = bool(simplified == 0)
        except Exception as exc:  # pragma: no cover
            logger.debug("تعذر التبسيط الرمزي: %s", exc)
            simplified = difference
            symbolic_equal = False
        numeric_equal = True if symbolic_equal else self._numeric_equivalent(left, right)
        return {
            "symbolic_equal": symbolic_equal,
            "numeric_equal": numeric_equal,
            "valid": bool(symbolic_equal or numeric_equal is True),
            "residual": str(simplified),
        }

    # -- التحققات -------------------------------------------------------
    def verify_derivative(self, expr_str: str, var_str: str, expected_deriv_str: str) -> Dict[str, Any]:
        try:
            expr = self.parse(expr_str)
            var = sp.Symbol(str(var_str))
            expected = self.parse(expected_deriv_str)
            actual = sp.diff(expr, var)
            outcome = self._symbolic_or_numeric(actual - expected, actual, expected)
            return {
                "valid": outcome["valid"],
                "computed": str(actual),
                "expected": str(expected),
                "residual": outcome["residual"],
                "symbolic_equal": outcome["symbolic_equal"],
                "numeric_equal": outcome["numeric_equal"],
            }
        except Exception as exc:
            logger.error("خطأ في التحقق من المشتقة: %s", exc)
            return {"valid": False, "error": str(exc)}

    def verify_integral(self, integrand_str: str, var_str: str, expected_integral_str: str) -> Dict[str, Any]:
        try:
            integrand = self.parse(integrand_str)
            var = sp.Symbol(str(var_str))
            expected = self.parse(expected_integral_str)
            derivative_of_expected = sp.diff(expected, var)
            outcome = self._symbolic_or_numeric(derivative_of_expected - integrand, derivative_of_expected, integrand)
            return {
                "valid": outcome["valid"],
                "derivative_of_expected": str(derivative_of_expected),
                "integrand": str(integrand),
                "residual": outcome["residual"],
                "symbolic_equal": outcome["symbolic_equal"],
                "numeric_equal": outcome["numeric_equal"],
            }
        except Exception as exc:
            logger.error("خطأ في التحقق من التكامل: %s", exc)
            return {"valid": False, "error": str(exc)}

    def verify_laplace(
        self,
        time_expr_str: str,
        t_var: str = "t",
        s_var: str = "s",
        expected_s_str: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            t = sp.Symbol(str(t_var), positive=True)
            s = sp.Symbol(str(s_var))
            expr = self._rebind(self.parse(time_expr_str), {str(t_var): t, str(s_var): s})
            transform, region, _ = laplace_transform(expr, t, s, noconds=False)
            result: Dict[str, Any] = {
                "computed_laplace": str(transform),
                "roc": str(region),
                "valid": True,
            }
            if expected_s_str is not None:
                expected = self._rebind(self.parse(expected_s_str), {str(s_var): s})
                outcome = self._symbolic_or_numeric(transform - expected, transform, expected)
                result.update(
                    {
                        "valid": outcome["valid"],
                        "expected": str(expected),
                        "residual": outcome["residual"],
                    }
                )
            return result
        except Exception as exc:
            logger.error("خطأ في تحويل لابلاس: %s", exc)
            return {"valid": False, "error": str(exc)}

    def verify_fourier(
        self,
        time_expr_str: str,
        t_var: str = "t",
        w_var: str = "w",
        expected_w_str: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            t = sp.Symbol(str(t_var), real=True)
            w = sp.Symbol(str(w_var), real=True)
            expr = self._rebind(self.parse(time_expr_str), {str(t_var): t, str(w_var): w})
            transform = fourier_transform(expr, t, w)
            result: Dict[str, Any] = {"computed_fourier": str(transform), "valid": True}
            if expected_w_str is not None:
                expected = self._rebind(self.parse(expected_w_str), {str(w_var): w})
                outcome = self._symbolic_or_numeric(transform - expected, transform, expected)
                result.update(
                    {
                        "valid": outcome["valid"],
                        "expected": str(expected),
                        "residual": outcome["residual"],
                    }
                )
            return result
        except Exception as exc:
            logger.error("خطأ في تحويل فورييه: %s", exc)
            return {"valid": False, "error": str(exc)}

    def verify_identity_and_numeric(self, lhs_str: str, rhs_str: str) -> Dict[str, Any]:
        """مقارنة طرفي معادلة/إثبات رمزياً ثم عددياً."""
        try:
            lhs = self.parse(lhs_str)
            rhs = self.parse(rhs_str)
            outcome = self._symbolic_or_numeric(lhs - rhs, lhs, rhs)
            return {
                "symbolic_equal": outcome["symbolic_equal"],
                "numeric_equal": outcome["numeric_equal"],
                "valid": outcome["valid"],
                "residual": outcome["residual"],
                "lhs": str(lhs),
                "rhs": str(rhs),
            }
        except Exception as exc:
            logger.error("خطأ في التحقق من التطابق: %s", exc)
            return {"valid": False, "error": str(exc)}

    @staticmethod
    def check_si_units(lhs_unit: str, rhs_unit: str) -> Dict[str, Any]:
        """يفحص تطابق وحدتين، ويدعم التعبيرات المركبة."""
        try:
            lhs_dims = parse_unit(lhs_unit)
        except UnitParseError as exc:
            return {"valid": False, "error": f"وحدة يسرى غير صالحة ({lhs_unit}): {exc}"}
        try:
            rhs_dims = parse_unit(rhs_unit)
        except UnitParseError as exc:
            return {"valid": False, "error": f"وحدة يمنى غير صالحة ({rhs_unit}): {exc}"}
        return {
            "valid": lhs_dims == rhs_dims,
            "lhs_unit": lhs_unit,
            "rhs_unit": rhs_unit,
            "lhs_dims": lhs_dims,
            "rhs_dims": rhs_dims,
        }

    # -- الواجهة الموحدة ------------------------------------------------
    def run_checks(self, payload: Optional[Dict[str, Any]]) -> VerificationResult:
        """ينفّذ كل الفحوص الموجودة في ``payload`` ويرجع النتيجة المجمّعة."""
        checks: Dict[str, Any] = {}
        errors: List[str] = []
        if not payload:
            return VerificationResult(ok=False, checks=checks, errors=["لا يوجد ما يمكن التحقق منه."])

        if "identity" in payload:
            identity = payload["identity"]
            result = self.verify_identity_and_numeric(identity["lhs"], identity["rhs"])
            checks["identity"] = result
            if not result.get("valid"):
                errors.append("فشل التحقق الرمزي/العددي للمعادلة: " + str(result.get("residual") or result.get("error")))

        for position, identity in enumerate(payload.get("identities", []) or [], start=1):
            result = self.verify_identity_and_numeric(identity["lhs"], identity["rhs"])
            checks[f"identity_{position}"] = result
            if not result.get("valid"):
                errors.append(
                    f"فشل التحقق من التطابق رقم {position}: "
                    + str(result.get("residual") or result.get("error"))
                )

        if "derivative" in payload:
            item = payload["derivative"]
            result = self.verify_derivative(item["expr"], item["var"], item["expected"])
            checks["derivative"] = result
            if not result.get("valid"):
                errors.append("فشل التحقق من المشتقة: " + str(result.get("residual") or result.get("error")))

        if "integral" in payload:
            item = payload["integral"]
            result = self.verify_integral(item["integrand"], item["var"], item["expected"])
            checks["integral"] = result
            if not result.get("valid"):
                errors.append("فشل التحقق من التكامل: " + str(result.get("residual") or result.get("error")))

        if "laplace" in payload:
            item = payload["laplace"]
            result = self.verify_laplace(
                item["expr"],
                t_var=item.get("t_var", "t"),
                s_var=item.get("s_var", "s"),
                expected_s_str=item.get("expected"),
            )
            checks["laplace"] = result
            if not result.get("valid"):
                errors.append("فشل التحقق من تحويل لابلاس: " + str(result.get("residual") or result.get("error")))

        if "fourier" in payload:
            item = payload["fourier"]
            result = self.verify_fourier(
                item["expr"],
                t_var=item.get("t_var", "t"),
                w_var=item.get("w_var", "w"),
                expected_w_str=item.get("expected"),
            )
            checks["fourier"] = result
            if not result.get("valid"):
                errors.append("فشل التحقق من تحويل فورييه: " + str(result.get("residual") or result.get("error")))

        if "units" in payload:
            item = payload["units"]
            result = self.check_si_units(item["lhs_unit"], item["rhs_unit"])
            checks["units"] = result
            if not result.get("valid"):
                errors.append("عدم تطابق وحدات SI: " + str(result.get("error") or result.get("lhs_dims")))

        return VerificationResult(ok=len(errors) == 0, checks=checks, errors=errors)


DEMO_PAYLOAD: Dict[str, Any] = {
    "derivative": {"expr": "x**3", "var": "x", "expected": "3*x**2"},
    "integral": {"integrand": "cos(x)", "var": "x", "expected": "sin(x)"},
    "laplace": {"expr": "exp(-2*t)", "expected": "1/(s + 2)"},
    "units": {"lhs_unit": "V", "rhs_unit": "kg*m**2/(s**3*A)"},
    "identity": {"lhs": "sin(x)**2 + cos(x)**2", "rhs": "1"},
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="تجربة محرك التحقق الرياضي.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--demo", action="store_true", help="تشغيل فحوص تجريبية")
    parser.add_argument("--payload", default=None, help="ملف JSON يحتوي الفحوص المطلوبة")
    args = parser.parse_args(argv)

    verifier = MathVerifier(args.config)
    if args.payload:
        payload = json.loads(open(args.payload, encoding="utf-8").read())
    else:
        payload = DEMO_PAYLOAD
    result = verifier.run_checks(payload)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
