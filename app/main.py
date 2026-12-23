"""واجهة FastAPI للوكيل الهندسي.

التشغيل:
    uvicorn app.main:app --host 127.0.0.1 --port 8000
    # لتفعيل الاسترجاع (يحتاج تنزيل نماذج التضمين):
    TUTOR_ENABLE_RAG=1 uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent.tutor_agent import EngineeringTutorAgent
from src.config_loader import cfg_get, load_config, setup_logging
from src.verifier.math_verifier import MathVerifier

logger = logging.getLogger(__name__)

CONFIG_PATH = os.environ.get("TUTOR_CONFIG") or None
ENABLE_RAG = os.environ.get("TUTOR_ENABLE_RAG", "0") in {"1", "true", "True", "yes"}

app = FastAPI(title="Engineering Tutor Pipeline API", version="1.1.0")


@lru_cache(maxsize=1)
def get_agent() -> EngineeringTutorAgent:
    """يُنشأ الوكيل عند أول طلب، لا عند استيراد الوحدة."""
    cfg = load_config(CONFIG_PATH)
    setup_logging(cfg_get(cfg, "project.log_level", "INFO"))
    logger.info("تهيئة الوكيل (RAG=%s)", ENABLE_RAG)
    return EngineeringTutorAgent(config_path=CONFIG_PATH, enable_rag=ENABLE_RAG)


@lru_cache(maxsize=1)
def get_verifier() -> MathVerifier:
    return MathVerifier(CONFIG_PATH)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="سؤال الطالب")
    provided_params: Optional[Dict[str, Any]] = None
    math_check_payload: Optional[Dict[str, Any]] = None


class VerifyRequest(BaseModel):
    payload: Dict[str, Any]


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: Optional[int] = None


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "rag_enabled": ENABLE_RAG}


@app.post("/ask")
def ask(request: AskRequest) -> Dict[str, Any]:
    try:
        response = get_agent().answer(
            question=request.question,
            provided_params=request.provided_params,
            math_check_payload=request.math_check_payload,
        )
    except Exception as exc:  # pragma: no cover - يعتمد على وقت التشغيل
        logger.exception("فشل تنفيذ /ask")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return response.to_dict()


@app.post("/verify")
def verify(request: VerifyRequest) -> Dict[str, Any]:
    try:
        result = get_verifier().run_checks(request.payload)
    except Exception as exc:  # pragma: no cover
        logger.exception("فشل تنفيذ /verify")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result.to_dict()


@app.post("/retrieve")
def retrieve(request: RetrieveRequest) -> Dict[str, Any]:
    agent = get_agent()
    if agent.retriever is None:
        raise HTTPException(
            status_code=503,
            detail="الاسترجاع غير مفعّل. شغّل الخدمة مع TUTOR_ENABLE_RAG=1 بعد الفهرسة.",
        )
    try:
        results: List[Any] = agent.retriever.retrieve(request.query, top_k=request.top_k)
    except Exception as exc:  # pragma: no cover
        logger.exception("فشل تنفيذ /retrieve")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"query": request.query, "results": [item.to_dict() for item in results]}
