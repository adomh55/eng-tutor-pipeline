"""اختبارات حلقة الوكيل وإلزام التحقق قبل الإجابة."""

from __future__ import annotations

import unittest
from typing import Any, Dict, List, Optional, Sequence

from src.agent.tutor_agent import (
    EngineeringTutorAgent,
    TemplateGenerator,
    extract_math_payload,
)
from src.rag.hybrid_retriever import RetrievalResult
from tests.helpers import make_temp_config, make_temp_dir


class ScriptedGenerator:
    """مولّد يعيد نصوصاً محددة بالترتيب لاختبار إعادة المحاولة."""

    def __init__(self, answers: Sequence[str]) -> None:
        self.answers = list(answers)
        self.calls: List[Dict[str, Any]] = []

    def generate(
        self,
        question: str,
        context: str,
        feedback: Optional[Sequence[str]] = None,
        math_block: str = "",
    ) -> str:
        self.calls.append({"question": question, "feedback": feedback, "math_block": math_block})
        index = min(len(self.calls) - 1, len(self.answers) - 1)
        return self.answers[index]


class FakeRetriever:
    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievalResult]:
        return [
            RetrievalResult(
                chunk_id="c1",
                text="قانون أوم: V = I * R",
                source_file="signals.pdf",
                page=4,
                chapter="Chapter 1",
                content_type="law",
                score=0.9,
            )
        ]


class ExtractPayloadTests(unittest.TestCase):
    def test_single_equation(self) -> None:
        payload = extract_math_payload("نص $$1 + 1 = 2$$ نهاية")
        self.assertEqual(payload, {"identities": [{"lhs": "1 + 1", "rhs": "2"}]})

    def test_multiple_equations(self) -> None:
        payload = extract_math_payload("$$a = b$$\n$$c = d$$")
        self.assertEqual(len(payload["identities"]), 2)

    def test_no_math(self) -> None:
        self.assertIsNone(extract_math_payload("لا توجد معادلات هنا"))

    def test_ignores_ambiguous_equations(self) -> None:
        self.assertIsNone(extract_math_payload("$$a = b = c$$"))


class AgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = make_temp_dir()
        self.config_path = make_temp_config(self.directory)

    def build_agent(self, generator: Any = None, retriever: Any = None) -> EngineeringTutorAgent:
        return EngineeringTutorAgent(
            config_path=self.config_path,
            enable_rag=False,
            generator=generator,
            retriever=retriever,
        )

    def test_missing_inputs_stops_without_guessing(self) -> None:
        agent = self.build_agent()
        response = agent.answer("احسب قيمة الجهد في الدائرة")
        self.assertTrue(response.missing_inputs)
        self.assertEqual(response.attempts, 0)
        self.assertIn("المعطيات الناقصة", response.answer)

    def test_no_missing_inputs_when_values_provided(self) -> None:
        agent = self.build_agent()
        response = agent.answer(
            "احسب قيمة الجهد في الدائرة", provided_params={"جهد": 5}
        )
        self.assertEqual(response.missing_inputs, [])

    def test_template_answer_has_five_sections(self) -> None:
        agent = self.build_agent()
        response = agent.answer("اشرح قانون أوم من المبادئ الأولى")
        for marker in ("الافتراضات", "القانون الأساسي", "خطوات الاشتقاق", "التحقق", "المرجع"):
            self.assertIn(marker, response.answer)

    def test_no_math_claims_means_unverified_not_failed(self) -> None:
        generator = ScriptedGenerator(["شرح نظري بدون معادلات."])
        agent = self.build_agent(generator=generator)
        response = agent.answer("اشرح الفرق بين النظام الخطي وغير الخطي")
        self.assertIsNone(response.verified)
        self.assertEqual(response.attempts, 1)

    def test_explicit_payload_is_verified(self) -> None:
        agent = self.build_agent()
        response = agent.answer(
            "اشتق مشتقة x^3",
            math_check_payload={"derivative": {"expr": "x**3", "var": "x", "expected": "3*x**2"}},
        )
        self.assertTrue(response.verified)
        self.assertTrue(response.verification.ok)
        self.assertIn("حالة التحقق: ناجح", response.answer)

    def test_verification_loop_retries_and_recovers(self) -> None:
        generator = ScriptedGenerator(
            [
                "1. الافتراضات: لا شيء.\n\n$$1 + 1 = 3$$",
                "1. الافتراضات: لا شيء.\n\n$$1 + 1 = 2$$",
            ]
        )
        agent = self.build_agent(generator=generator)
        response = agent.answer("تحقق من المعادلة")
        self.assertEqual(response.attempts, 2)
        self.assertTrue(response.verified)
        self.assertIsNotNone(generator.calls[1]["feedback"])

    def test_verification_failure_is_flagged(self) -> None:
        generator = ScriptedGenerator(["$$2 + 2 = 5$$"])
        agent = self.build_agent(generator=generator)
        response = agent.answer("تحقق من المعادلة")
        self.assertFalse(response.verified)
        self.assertEqual(response.attempts, 2)
        self.assertTrue(response.answer.startswith("تنبيه"))

    def test_citations_come_from_retriever(self) -> None:
        agent = self.build_agent(retriever=FakeRetriever())
        response = agent.answer("ما هو قانون أوم؟")
        self.assertEqual(len(response.citations), 1)
        self.assertEqual(response.citations[0]["source_file"], "signals.pdf")
        self.assertEqual(response.citations[0]["page"], 4)
        self.assertIn("signals.pdf", response.answer)

    def test_empty_question_raises(self) -> None:
        agent = self.build_agent()
        with self.assertRaises(ValueError):
            agent.answer("   ")

    def test_response_serialization(self) -> None:
        agent = self.build_agent()
        payload = agent.answer("اشرح الاستقرار").to_dict()
        for key in ("question", "answer", "missing_inputs", "citations", "verification", "verified"):
            self.assertIn(key, payload)


class TemplateGeneratorTests(unittest.TestCase):
    def test_feedback_is_reflected(self) -> None:
        generator = TemplateGenerator()
        text = generator.generate(
            question="س", context="", feedback=["فشل التحقق"], math_block="$$1 = 1$$"
        )
        self.assertIn("فشل التحقق في المحاولة السابقة", text)


if __name__ == "__main__":
    unittest.main()
