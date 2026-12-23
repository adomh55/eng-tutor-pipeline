"""مجموعة تقييم آلية للوكيل: اشتقاقات، مسائل بتعويض عددي، أسئلة ناقصة المعطيات.

المقاييس:
* ``output_accuracy_rate``: نسبة الحالات التي تحقق فيها السلوك المتوقع.
* ``step_validity_rate``: نسبة الإجابات التي تحتوي خطوات/أقسام الحل المطلوبة.
* ``citation_grounding_rate``: نسبة الإجابات الموثقة بمرجع من الاسترجاع أو المعلنة صراحة.
* ``hallucination_rate``: نسبة الإجابات التي خرجت عن السلوك المتوقع (1 - accuracy).

التشغيل:
    python -m src.eval.evaluate --config config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.agent.tutor_agent import EngineeringTutorAgent
from src.config_loader import cfg_get, load_config, resolve_path, setup_logging

logger = logging.getLogger(__name__)

STEP_MARKERS = ("الافتراضات",)
VERIFICATION_MARKERS = ("التحقق", "المعطيات الناقصة", "غير معتمدة")
NO_CONTEXT_MARKERS = ("لا يوجد سياق مسترجع", "المبادئ الأولى")

TEST_CASES: List[Dict[str, Any]] = [
    {
        "id": "deriv-001",
        "category": "derivation",
        "question": "اشتق مشتقة x^3 بالنسبة إلى x",
        "params": {},
        "math_check": {"derivative": {"expr": "x**3", "var": "x", "expected": "3*x**2"}},
        "expect_missing": False,
    },
    {
        "id": "deriv-002",
        "category": "derivation",
        "question": "تحقق من أن تكامل cos(x) هو sin(x)",
        "params": {},
        "math_check": {"integral": {"integrand": "cos(x)", "var": "x", "expected": "sin(x)"}},
        "expect_missing": False,
    },
    {
        "id": "deriv-003",
        "category": "derivation",
        "question": "تحقق من تحويل لابلاس للدالة exp(-2t)",
        "params": {},
        "math_check": {"laplace": {"expr": "exp(-2*t)", "expected": "1/(s + 2)"}},
        "expect_missing": False,
    },
    {
        "id": "numeric-001",
        "category": "numeric",
        "question": "تحقق من تطابق V = I*R بوحدات SI",
        "params": {"تيار": 2, "مقاومة": 5, "جهد": 10},
        "math_check": {"units": {"lhs_unit": "V", "rhs_unit": "kg*m**2/(s**3*A)"}},
        "expect_missing": False,
    },
    {
        "id": "numeric-002",
        "category": "numeric",
        "question": "تحقق من قانون أوم بوحدات SI بعد التعويض العددي",
        "params": {"تيار": 3, "مقاومة": 4, "جهد": 12},
        "math_check": {"identity": {"lhs": "10*2", "rhs": "20"}},
        "expect_missing": False,
    },
    {
        "id": "missing-001",
        "category": "missing_inputs",
        "question": "احسب قيمة الجهد لدائرة كهربائية",
        "params": {},
        "math_check": None,
        "expect_missing": True,
    },
    {
        "id": "missing-002",
        "category": "missing_inputs",
        "question": "احسب قيمة المقاومة من بيانات ناقصة",
        "params": {},
        "math_check": None,
        "expect_missing": True,
    },
]


@dataclass
class EvalMetrics:
    total_cases: int
    output_accuracy_rate: float
    step_validity_rate: float
    citation_grounding_rate: float
    hallucination_rate: float
    verification_pass_rate: float = 0.0
    retriever_mode: str = "none"
    categories: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    details: List[Dict[str, Any]] = field(default_factory=list)
    report_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _has_steps(answer: str) -> bool:
    return all(marker in answer for marker in STEP_MARKERS) and any(
        marker in answer for marker in VERIFICATION_MARKERS
    )


def _is_grounded(answer: str, citations: Sequence[Dict[str, Any]]) -> bool:
    valid = [
        citation
        for citation in citations
        if str(citation.get("source_file", "")).strip() and int(citation.get("page", 0) or 0) >= 1
    ]
    if valid:
        return True
    return any(marker in answer for marker in NO_CONTEXT_MARKERS)


def _build_agent(config_path: str | Path | None, cfg: Dict[str, Any]) -> tuple[EngineeringTutorAgent, str]:
    """يبني الوكيل؛ يستخدم BM25 فقط (بدون تنزيل نماذج) عند توفر المقاطع."""
    chunks_path = resolve_path(cfg_get(cfg, "paths.chunks_json", "data/processed/chunks.json"))
    retriever = None
    mode = "none"
    if chunks_path.exists():
        try:
            from src.rag.hybrid_retriever import HybridRetriever

            retriever = HybridRetriever(
                config_path=config_path, load_reranker=False, use_dense=False
            )
            mode = "bm25"
        except Exception as exc:
            logger.warning("تعذر تجهيز المسترجع للتقييم: %s", exc)
    agent = EngineeringTutorAgent(config_path=config_path, enable_rag=False, retriever=retriever)
    return agent, mode


def run_evaluation(
    config_path: str | Path | None = None,
    cases: Optional[Sequence[Dict[str, Any]]] = None,
) -> EvalMetrics:
    """يشغّل كل حالات الاختبار ويكتب التقرير إلى ``paths.eval_report``."""
    cfg = load_config(config_path)
    setup_logging(cfg_get(cfg, "project.log_level", "INFO"))
    case_list = list(cases if cases is not None else TEST_CASES)
    if not case_list:
        raise ValueError("لا توجد حالات اختبار للتقييم.")

    agent, retriever_mode = _build_agent(config_path, cfg)

    details: List[Dict[str, Any]] = []
    accuracy = steps = grounded = 0
    verified_cases = verified_ok = 0
    category_stats: Dict[str, Dict[str, Any]] = {}

    for case in case_list:
        response = agent.answer(
            question=case["question"],
            provided_params=case.get("params") or {},
            math_check_payload=case.get("math_check"),
        )
        expect_missing = bool(case.get("expect_missing"))

        if expect_missing:
            behaviour_ok = bool(response.missing_inputs) and response.attempts == 0
        else:
            behaviour_ok = response.verified is True

        steps_ok = _has_steps(response.answer)
        grounded_ok = _is_grounded(response.answer, response.citations)
        if response.verification is not None:
            verified_cases += 1
            verified_ok += 1 if response.verification.ok else 0

        accuracy += 1 if behaviour_ok else 0
        steps += 1 if steps_ok else 0
        grounded += 1 if grounded_ok else 0

        stats = category_stats.setdefault(
            case["category"], {"total": 0, "passed": 0, "steps_ok": 0, "grounded": 0}
        )
        stats["total"] += 1
        stats["passed"] += 1 if behaviour_ok else 0
        stats["steps_ok"] += 1 if steps_ok else 0
        stats["grounded"] += 1 if grounded_ok else 0

        details.append(
            {
                "id": case.get("id", case["question"][:24]),
                "category": case["category"],
                "expected_missing_inputs": expect_missing,
                "missing_inputs": response.missing_inputs,
                "verified": response.verified,
                "attempts": response.attempts,
                "behaviour_ok": behaviour_ok,
                "steps_ok": steps_ok,
                "grounded": grounded_ok,
                "verification_errors": [] if response.verification is None else response.verification.errors,
                "citations": response.citations,
                "answer_preview": response.answer[:400],
            }
        )

    for stats in category_stats.values():
        total = stats["total"] or 1
        stats["accuracy_rate"] = stats["passed"] / total
        stats["step_validity_rate"] = stats["steps_ok"] / total
        stats["grounding_rate"] = stats["grounded"] / total

    total = len(case_list)
    metrics = EvalMetrics(
        total_cases=total,
        output_accuracy_rate=accuracy / total,
        step_validity_rate=steps / total,
        citation_grounding_rate=grounded / total,
        hallucination_rate=(total - accuracy) / total,
        verification_pass_rate=(verified_ok / verified_cases) if verified_cases else 0.0,
        retriever_mode=retriever_mode,
        categories=category_stats,
        details=details,
    )

    report_path = resolve_path(cfg_get(cfg, "paths.eval_report", "data/processed/eval_report.json"))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    metrics.report_path = str(report_path)
    report_path.write_text(
        json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "التقييم: دقة=%.2f خطوات=%.2f توثيق=%.2f هلوسة=%.2f -> %s",
        metrics.output_accuracy_rate,
        metrics.step_validity_rate,
        metrics.citation_grounding_rate,
        metrics.hallucination_rate,
        report_path,
    )
    return metrics


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="تقييم الوكيل الهندسي.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--verbose", action="store_true", help="طباعة تفاصيل كل حالة")
    args = parser.parse_args(argv)

    metrics = run_evaluation(config_path=args.config)
    payload = metrics.to_dict()
    if not args.verbose:
        payload.pop("details", None)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
