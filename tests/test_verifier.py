"""اختبارات محرك التحقق الرياضي والوحدات."""

from __future__ import annotations

import unittest

from src.verifier.math_verifier import (
    SI_BASE_UNITS,
    MathVerifier,
    UnitParseError,
    parse_unit,
)


class VerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.verifier = MathVerifier()

    def test_derivative_valid(self) -> None:
        result = self.verifier.verify_derivative("x**3", "x", "3*x**2")
        self.assertTrue(result["valid"])
        self.assertTrue(result["symbolic_equal"])

    def test_derivative_invalid(self) -> None:
        result = self.verifier.verify_derivative("x**3", "x", "2*x")
        self.assertFalse(result["valid"])

    def test_derivative_with_trig_identity(self) -> None:
        result = self.verifier.verify_derivative("sin(x)**2", "x", "2*sin(x)*cos(x)")
        self.assertTrue(result["valid"])

    def test_integral_valid(self) -> None:
        result = self.verifier.verify_integral("cos(x)", "x", "sin(x)")
        self.assertTrue(result["valid"])

    def test_integral_invalid(self) -> None:
        result = self.verifier.verify_integral("cos(x)", "x", "cos(x)")
        self.assertFalse(result["valid"])

    def test_laplace(self) -> None:
        result = self.verifier.verify_laplace("exp(-2*t)", expected_s_str="1/(s + 2)")
        self.assertTrue(result["valid"])
        self.assertIn("s", result["computed_laplace"])

    def test_laplace_wrong_expected(self) -> None:
        result = self.verifier.verify_laplace("exp(-2*t)", expected_s_str="1/(s + 3)")
        self.assertFalse(result["valid"])

    def test_fourier_computes(self) -> None:
        result = self.verifier.verify_fourier("exp(-t**2)")
        self.assertTrue(result["valid"])
        self.assertIn("computed_fourier", result)

    def test_identity(self) -> None:
        result = self.verifier.verify_identity_and_numeric("sin(x)**2 + cos(x)**2", "1")
        self.assertTrue(result["valid"])

    def test_identity_false(self) -> None:
        result = self.verifier.verify_identity_and_numeric("x**2", "x**3")
        self.assertFalse(result["valid"])

    def test_invalid_expression_returns_error(self) -> None:
        result = self.verifier.verify_derivative("x**", "x", "1")
        self.assertFalse(result["valid"])
        self.assertIn("error", result)


class UnitTests(unittest.TestCase):
    def test_same_units(self) -> None:
        self.assertTrue(MathVerifier.check_si_units("V", "V")["valid"])

    def test_derived_expression_matches(self) -> None:
        result = MathVerifier.check_si_units("V", "kg*m**2/(s**3*A)")
        self.assertTrue(result["valid"], result)

    def test_incompatible_units(self) -> None:
        self.assertFalse(MathVerifier.check_si_units("V", "ohm")["valid"])

    def test_force_dimensions(self) -> None:
        self.assertEqual(parse_unit("kg*m/s**2"), SI_BASE_UNITS["N"])
        self.assertEqual(parse_unit("kg*m*s^-2"), SI_BASE_UNITS["N"])

    def test_power_of_compound(self) -> None:
        self.assertEqual(parse_unit("(m/s)**2"), {"L": 2, "T": -2})

    def test_alias_ohm_symbol(self) -> None:
        self.assertEqual(parse_unit("Ω"), SI_BASE_UNITS["ohm"])

    def test_unknown_unit_raises(self) -> None:
        with self.assertRaises(UnitParseError):
            parse_unit("furlong")

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(UnitParseError):
            parse_unit("kg**")


class RunChecksTests(unittest.TestCase):
    def test_all_checks_pass(self) -> None:
        verifier = MathVerifier()
        payload = {
            "derivative": {"expr": "x**3", "var": "x", "expected": "3*x**2"},
            "integral": {"integrand": "cos(x)", "var": "x", "expected": "sin(x)"},
            "identity": {"lhs": "10*2", "rhs": "20"},
            "units": {"lhs_unit": "V", "rhs_unit": "V"},
        }
        result = verifier.run_checks(payload)
        self.assertTrue(result.ok)
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.checks), 4)

    def test_failures_are_collected(self) -> None:
        verifier = MathVerifier()
        payload = {
            "identity": {"lhs": "1 + 1", "rhs": "3"},
            "units": {"lhs_unit": "V", "rhs_unit": "ohm"},
        }
        result = verifier.run_checks(payload)
        self.assertFalse(result.ok)
        self.assertEqual(len(result.errors), 2)

    def test_multiple_identities(self) -> None:
        verifier = MathVerifier()
        result = verifier.run_checks(
            {"identities": [{"lhs": "2 + 2", "rhs": "4"}, {"lhs": "3*3", "rhs": "9"}]}
        )
        self.assertTrue(result.ok)

    def test_empty_payload_fails_loudly(self) -> None:
        result = MathVerifier().run_checks({})
        self.assertFalse(result.ok)
        self.assertTrue(result.errors)


if __name__ == "__main__":
    unittest.main()
