"""حلقة الاستدلال: تجمع النموذج مع RAG وverifier وتفرض التحقق قبل الإجابة.

قواعد الوكيل (كما في system_prompt داخل config.yaml):
* ذكر الافتراضات قبل أي حل.
* عدم اختراع قوانين أو أرقام غير موجودة في السياق المسترجع.
* استدعاء verifier قبل عرض أي معادلة أو حساب.
* إذا كانت المعطيات ناقصة: تحديد الناقص والتوقف عن التخمين.

التشغيل:
    python -m src.agent.tutor_agent --question "اشتق مشتقة x^3 بالنسبة إلى x" \
        --math-payload '{"derivative": {"expr": "x**3", "var": "x", "expected": "3*x**2"}}'
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from src.config_loader import cfg_get, load_config, setup_logging
from src.verifier.math_verifier import MathVerifier, VerificationResult

logger = logging.getLogger(__name__)

DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)


@dataclass
class AgentResponse:
    question: str
    answer: str
    missing_inputs: List[str] = field(default_factory=list)
    citations: List[Dict[str, Any]] = field(default_factory=list)
    verification: Optional[VerificationResult] = None
    verified: Optional[bool] = None
    attempts: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "missing_inputs": self.missing_inputs,
            "citations": self.citations,
            "verification": None if self.verification is None else self.verification.to_dict(),
            "verified": self.verified,
            "attempts": self.attempts,
        }


def extract_math_payload(answer_text: str) -> Optional[Dict[str, Any]]:
    """يستخرج المعادلات المعروضة ``$$lhs = rhs$$`` لتحويلها إلى فحوص تحقق."""
    identities: List[Dict[str, str]] = []
    for block in DISPLAY_MATH_RE.findall(answer_text or ""):
        equation = block.strip().rstrip(".")
        if equation.count("=") != 1:
            continue
        lhs, rhs = equation.split("=", 1)
        lhs, rhs = lhs.strip(), rhs.strip()
        if lhs and rhs:
            identities.append({"lhs": lhs, "rhs": rhs})
    if not identities:
        return None
    return {"identities": identities}


def _render_math_block(payload: Optional[Dict[str, Any]]) -> str:
    """يعرض المعادلات/النتائج في نص الإجابة (بدون كسر صيغة ``$$``)."""
    if not payload:
        return ""
    lines: List[str] = []
    for key in ("identity",):
        item = payload.get(key)
        if item:
            lines.append(f"$${item['lhs']} = {item['rhs']}$$")
    for item in payload.get("identities", []) or []:
        lines.append(f"$${item['lhs']} = {item['rhs']}$$")
    if "derivative" in payload:
        item = payload["derivative"]
        lines.append(f"- المشتقة: d/d{item['var']}({item['expr']}) = {item['expected']}")
    if "integral" in payload:
        item = payload["integral"]
        lines.append(f"- التكامل: ∫{item['integrand']} d{item['var']} = {item['expected']}")
    if "laplace" in payload:
        item = payload["laplace"]
        lines.append(f"- لابلاس: L{{{item['expr']}}} = {item.get('expected', '(محسوبة)')}")
    if "fourier" in payload:
        item = payload["fourier"]
        lines.append(f"- فورييه: F{{{item['expr']}}} = {item.get('expected', '(محسوبة)')}")
    if "units" in payload:
        item = payload["units"]
        lines.append(f"- الوحدات: {item['lhs_unit']} مقابل {item['rhs_unit']}")
    return "\n".join(lines)


class TemplateGenerator:
    """مولّد بدون نموذج لغوي: يبني إجابة منظّمة من السياق والتحقق.

    يُستخدم افتراضياً (يعمل بدون GPU) ويصلح كخط أساس للمقارنة مع النموذج المدرَّب.
    """

    def __init__(self, system_prompt: str = "") -> None:
        self.system_prompt = system_prompt

    def generate(
        self,
        question: str,
        context: str,
        feedback: Optional[Sequence[str]] = None,
        math_block: str = "",
    ) -> str:
        sections = [
            "1. الافتراضات: نظام خطي وتطبيق القواعد الفيزيائية ضمن نطاق صلاحيتها، "
            "وشروط ابتدائية صفرية ما لم يُذكر خلاف ذلك.",
            "2. القانون الأساسي من المبادئ الأولى: يُعرض الاشتقاق الرمزي قبل أي تعويض عددي.",
            "3. خطوات الاشتقاق أو الحل:\n"
            + (math_block or "لا توجد معادلة صريحة في هذه المسألة.")
            + "\n\nالسياق المرجعي:\n"
            + (context or "لا يوجد سياق مسترجع."),
        ]
        if feedback:
            sections.append(
                "4. التحقق العددي/الحدودي: فشل التحقق في المحاولة السابقة، وتم إسقاط النتيجة "
                "غير الصحيحة وإعادة الحل. أسباب الفشل: " + "; ".join(str(item) for item in feedback)
            )
        else:
            sections.append(
                "4. التحقق العددي/الحدودي: تُمرَّر كل معادلة معروضة إلى محرك التحقق "
                "(SymPy/NumPy/وحدات SI) قبل اعتماد النتيجة."
            )
        sections.append("5. المرجع: السياق المسترجع أعلاه أو المبادئ الأولى.")
        return "\n".join(sections)


class HFGenerator:
    """مولّد يعتمد على نموذج Hugging Face محلي (قاعدة + محوّل LoRA اختياري)."""

    def __init__(
        self,
        model_name: str,
        adapter_path: Optional[str] = None,
        device: str = "auto",
        max_new_tokens: int = 1024,
        temperature: float = 0.1,
        system_prompt: str = "",
        load_in_4bit: bool = True,
    ) -> None:
        self.model_name = model_name
        self.adapter_path = adapter_path
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.system_prompt = system_prompt
        self.load_in_4bit = load_in_4bit
        self._tokenizer: Any = None
        self._model: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("تحميل نموذج التوليد: %s", self.model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        kwargs: Dict[str, Any] = {"device_map": self.device}
        if self.load_in_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        elif not torch.cuda.is_available():
            logger.warning("لا يوجد GPU: سيتم تحميل النموذج على CPU وقد يكون بطيئاً جداً.")

        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        if self.adapter_path:
            from peft import PeftModel

            logger.info("تحميل محوّل LoRA: %s", self.adapter_path)
            self._model = PeftModel.from_pretrained(self._model, self.adapter_path)
        self._model.eval()

    def generate(
        self,
        question: str,
        context: str,
        feedback: Optional[Sequence[str]] = None,
        math_block: str = "",
    ) -> str:
        import torch

        self._load()
        user_content = (
            f"السؤال: {question}\n\n"
            f"السياق المسترجع:\n{context}\n\n"
            "اكتب الإجابة بخمسة أقسام مرقّمة: 1. الافتراضات، 2. القانون الأساسي من المبادئ "
            "الأولى، 3. خطوات الاشتقاق أو الحل، 4. التحقق العددي/الحدودي، 5. المرجع. "
            "اكتب كل معادلة معروضة بين $$...$$."
        )
        if feedback:
            user_content += (
                "\n\nفشل التحقق في المحاولة السابقة. صحّح الخطأ ولا تكرره. الأسباب: "
                + "; ".join(str(item) for item in feedback)
            )

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
                top_p=0.95,
                pad_token_id=self._tokenizer.pad_token_id,
            )
        generated = output[0][inputs["input_ids"].shape[-1] :]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()


class EngineeringTutorAgent:
    """الوكيل الذي يربط الاسترجاع بالتحقق ويُعيد إجابة موثقة."""

    def __init__(
        self,
        config_path: str | None = None,
        enable_rag: bool = True,
        generator: Optional[Any] = None,
        retriever: Optional[Any] = None,
        verifier: Optional[MathVerifier] = None,
    ) -> None:
        self.cfg = load_config(config_path)
        setup_logging(cfg_get(self.cfg, "project.log_level", "INFO"))
        self.config_path = config_path
        agent_cfg = self.cfg.get("agent", {})
        self.system_prompt = str(agent_cfg.get("system_prompt", "")).strip()
        self.max_attempts = max(1, int(agent_cfg.get("max_verification_attempts", 2)))
        self.require_verification = bool(agent_cfg.get("require_verification", True))
        self.max_new_tokens = int(agent_cfg.get("max_new_tokens", 1024))
        self.temperature = float(agent_cfg.get("temperature", 0.1))

        self.verifier = verifier or MathVerifier(config_path)
        self.generator = generator or TemplateGenerator(system_prompt=self.system_prompt)

        self.retriever = retriever
        if self.retriever is None and enable_rag:
            try:
                from src.rag.hybrid_retriever import HybridRetriever

                self.retriever = HybridRetriever(
                    config_path=config_path,
                    load_reranker=bool(cfg_get(self.cfg, "rag.load_reranker", True)),
                )
            except Exception as exc:
                logger.warning("تشغيل الوكيل بدون RAG بسبب: %s", exc)

    # -- قواعد الوكيل ---------------------------------------------------
    @staticmethod
    def detect_missing_inputs(question: str, provided_params: Dict[str, Any]) -> List[str]:
        """يحدد القيم الناقصة بدل التخمين عند طلب حساب عددي."""
        required_keys = {
            "تيار": "قيمة التيار I",
            "جهد": "فرق الجهد V",
            "مقاومة": "قيمة المقاومة R",
            "تردد": "التردد f أو w",
            "سعة": "قيمة السعة C",
            "محاثة": "قيمة المحاثة L",
        }
        missing: List[str] = []
        wants_number = any(keyword in question for keyword in ["احسب", "أوجد", "قيمة عددية", "تعويض"])
        if not wants_number:
            return missing
        provided = provided_params or {}
        for keyword, label in required_keys.items():
            if keyword in question and str(provided.get(keyword, "")).strip() == "":
                missing.append(label)
        return missing

    def _retrieve(self, question: str) -> List[Any]:
        if self.retriever is None:
            return []
        try:
            return list(self.retriever.retrieve(question))
        except Exception as exc:
            logger.error("فشل الاسترجاع: %s", exc)
            return []

    def _generate(
        self,
        question: str,
        context: str,
        feedback: Optional[Sequence[str]],
        math_block: str,
    ) -> str:
        try:
            return str(
                self.generator.generate(
                    question=question,
                    context=context,
                    feedback=feedback,
                    math_block=math_block,
                )
            )
        except Exception as exc:
            logger.error("فشل توليد الإجابة: %s", exc)
            return (
                "1. الافتراضات: تعذر توليد إجابة بسبب خطأ في المولّد.\n"
                f"2. تفاصيل الخطأ: {exc}\n"
                "3. الإجراء: أعد المحاولة أو تحقق من إعدادات النموذج."
            )

    def answer(
        self,
        question: str,
        provided_params: Optional[Dict[str, Any]] = None,
        math_check_payload: Optional[Dict[str, Any]] = None,
    ) -> AgentResponse:
        """يولّد الإجابة، ويفرض التحقق الرياضي قبل اعتمادها."""
        if not question or not question.strip():
            raise ValueError("السؤال فارغ.")

        params = provided_params or {}
        missing = self.detect_missing_inputs(question, params)
        retrieved = self._retrieve(question)
        citations = [
            {
                "source_file": getattr(item, "source_file", ""),
                "page": getattr(item, "page", 0),
                "chapter": getattr(item, "chapter", ""),
                "score": getattr(item, "score", 0.0),
            }
            for item in retrieved
        ]

        if missing:
            message = (
                "1. الافتراضات: لم يتم تنفيذ التعويض العددي لعدم اكتمال المعطيات.\n"
                f"2. المعطيات الناقصة: {', '.join(missing)}.\n"
                "3. الإجراء: يرجى تزويد القيم الناقصة لإكمال الحل والتحقق، ولن يتم التخمين."
            )
            logger.info("تم إيقاف الحل بسبب معطيات ناقصة: %s", missing)
            return AgentResponse(
                question=question,
                answer=message,
                missing_inputs=missing,
                citations=citations,
                verification=None,
                verified=None,
                attempts=0,
            )

        try:
            from src.rag.hybrid_retriever import format_context

            context = format_context(retrieved)
        except Exception:  # pragma: no cover - احتياطي عند غياب وحدة RAG
            context = "\n".join(str(getattr(item, "text", "")) for item in retrieved)

        math_block = _render_math_block(math_check_payload)
        feedback: Optional[Sequence[str]] = None
        verification: Optional[VerificationResult] = None
        verified: Optional[bool] = None
        answer_text = ""
        attempts = 0

        for attempt in range(1, self.max_attempts + 1):
            attempts = attempt
            answer_text = self._generate(question, context, feedback, math_block)
            payload = math_check_payload or extract_math_payload(answer_text)
            if not payload:
                verified = None
                break
            verification = self.verifier.run_checks(payload)
            if verification.ok:
                verified = True
                break
            feedback = verification.errors
            logger.warning("فشل التحقق في المحاولة %d: %s", attempt, verification.errors)
        else:
            verified = False

        if verified is False:
            reasons = "; ".join(verification.errors) if verification else "غير محدد"
            answer_text = (
                "تنبيه: لم تنجح محاولات التحقق الرياضي، والنتيجة التالية غير معتمدة.\n"
                f"أسباب الفشل: {reasons}\n\n"
                + answer_text
            )
        elif verified is True and verification is not None:
            answer_text += f"\n\nحالة التحقق: ناجح (المحاولة {attempts})."

        return AgentResponse(
            question=question,
            answer=answer_text,
            missing_inputs=[],
            citations=citations,
            verification=verification,
            verified=verified,
            attempts=attempts,
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="سؤال الوكيل الهندسي من الطرفية.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--question", required=True)
    parser.add_argument("--math-payload", default=None, help="JSON لفحوص التحقق")
    parser.add_argument("--no-rag", action="store_true", help="تعطيل الاسترجاع")
    parser.add_argument("--use-llm", action="store_true", help="استخدام النموذج المدرَّب بدل القالب")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    generator = None
    if args.use_llm:
        generator = HFGenerator(
            model_name=str(cfg_get(cfg, "training.base_model", "Qwen/Qwen2.5-7B-Instruct")),
            adapter_path=str(cfg_get(cfg, "paths.lora_output_dir", "artifacts/qlora_adapter")),
            max_new_tokens=int(cfg_get(cfg, "agent.max_new_tokens", 1024)),
            temperature=float(cfg_get(cfg, "agent.temperature", 0.1)),
            system_prompt=str(cfg_get(cfg, "agent.system_prompt", "")),
        )

    agent = EngineeringTutorAgent(
        config_path=args.config, enable_rag=not args.no_rag, generator=generator
    )
    payload = json.loads(args.math_payload) if args.math_payload else None
    response = agent.answer(args.question, math_check_payload=payload)
    print(json.dumps(response.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
