"""اختبارات واجهة FastAPI (تُتخطى إن لم تكن fastapi/httpx مثبتة)."""

from __future__ import annotations

import unittest

try:
    from fastapi.testclient import TestClient

    from app.main import app

    API_AVAILABLE = True
except Exception:  # pragma: no cover - يعتمد على البيئة
    API_AVAILABLE = False


@unittest.skipUnless(API_AVAILABLE, "fastapi/httpx غير مثبتة")
class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_health(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_verify_endpoint(self) -> None:
        response = self.client.post(
            "/verify", json={"payload": {"units": {"lhs_unit": "V", "rhs_unit": "V"}}}
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])

    def test_ask_endpoint_verifies_math(self) -> None:
        response = self.client.post(
            "/ask",
            json={
                "question": "اشتق مشتقة x^3",
                "math_check_payload": {
                    "derivative": {"expr": "x**3", "var": "x", "expected": "3*x**2"}
                },
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["verified"])
        self.assertIn("answer", payload)

    def test_ask_endpoint_reports_missing_inputs(self) -> None:
        response = self.client.post("/ask", json={"question": "احسب قيمة الجهد"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["missing_inputs"])

    def test_retrieve_disabled_returns_503(self) -> None:
        response = self.client.post("/retrieve", json={"query": "قانون أوم"})
        self.assertEqual(response.status_code, 503)


if __name__ == "__main__":
    unittest.main()
