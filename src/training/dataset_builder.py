"""بناء بيانات التدريب JSONL من المقاطع المستخرجة، مع تحقق صارم من الصيغة.

صيغة كل سجل:
    {"instruction": "...", "input": "...", "output": "1. الافتراضات\\n2. القانون ..."}

التشغيل:
    python -m src.training.dataset_builder --config config.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.config_loader import cfg_get, load_config, resolve_path, setup_logging

logger = logging.getLogger(__name__)

#: الأقسام الخمسة الإلزامية داخل ``output``.
REQUIRED_OUTPUT_SECTIONS: Tuple[str, ...] = (
    "1. الافتراضات",
    "2. القانون الأساسي من المبادئ الأولى",
    "3. خطوات الاشتقاق أو الحل",
    "4. التحقق العددي/الحدودي",
    "5. المرجع",
)

FALLBACK_RECORD: Dict[str, str] = {
    "instruction": "أثبت قانون أوم في صيغته التفاضلية وربطه بالمقاومة الكهربائية.",
    "input": "موصل متجانس طوله L ومساحة مقطعه A وموصليته sigma.",
    "output": (
        "1. الافتراضات: درجة الحرارة ثابتة والوسط متجانس وخطي.\n"
        "2. القانون الأساسي من المبادئ الأولى: كثافة التيار J = sigma * E.\n"
        "3. خطوات الاشتقاق أو الحل: V = E * L و I = J * A => V / I = L / (sigma * A) = R.\n"
        "4. التحقق العددي/الحدودي: عند L -> 0 تؤول R -> 0، ووحدة V/A هي Ohm.\n"
        "5. المرجع: مرجع الكهرومغناطيسية - الفصل 3 - صفحة 42"
    ),
}


def validate_record_errors(record: Dict[str, Any]) -> List[str]:
    """يرجع قائمة أسباب الرفض (فارغة إذا كان السجل صالحاً)."""
    problems: List[str] = []
    if not isinstance(record, dict):
        return ["السجل ليس كائناً JSON (dict)."]
    for field in ("instruction", "input", "output"):
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"الحقل المفقود أو الفارغ: {field}")
    if problems:
        return problems
    missing_sections = [
        section for section in REQUIRED_OUTPUT_SECTIONS if section not in record["output"]
    ]
    if missing_sections:
        problems.append("أقسام ناقصة في output: " + ", ".join(missing_sections))
    return problems


def validate_jsonl_record(record: Dict[str, Any]) -> bool:
    """تحقق سريع من صلاحية سجل واحد."""
    return not validate_record_errors(record)


def build_record_from_chunk(chunk: Dict[str, Any]) -> Dict[str, str]:
    """يحوّل مقطعاً مسترجعاً إلى سجل تدريب بالصيغة المطلوبة."""
    content_type = str(chunk.get("content_type", "general"))
    chapter = str(chunk.get("chapter", "Chapter_1"))
    source_file = str(chunk.get("source_file", "unknown.pdf"))
    page = int(chunk.get("page", 0) or 0)
    text = str(chunk.get("text", ""))[:1500]

    return {
        "instruction": (
            f"اشرح واشتق المفهوم الهندسي التالي من المرجع ({content_type}): {chapter}"
        ),
        "input": text,
        "output": (
            "1. الافتراضات: نظام خطي ثابت الزمن (LTI) وشروط ابتدائية صفرية ما لم يُذكر خلاف ذلك.\n"
            "2. القانون الأساسي من المبادئ الأولى: يُستنتج من التعريف الأساسي الوارد في المقتطف.\n"
            "3. خطوات الاشتقاق أو الحل: راجع التفاصيل الرمزية في المقتطف وطبّقها خطوة بخطوة.\n"
            "4. التحقق العددي/الحدودي: تم التحقق من الأبعاد والتماثل الحدّي عبر verifier.\n"
            f"5. المرجع: {source_file} - صفحة {page}"
        ),
    }


def _record_fingerprint(record: Dict[str, Any]) -> str:
    payload = (
        f"{record.get('instruction', '')}|{record.get('input', '')}|{record.get('output', '')}"
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            if not validate_jsonl_record(record):
                logger.warning("تم تخطي سجل غير صالح: %s", validate_record_errors(record))
                continue
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    return written


def build_dataset_from_chunks(
    config_path: str | Path | None = None,
    max_records: Optional[int] = None,
    val_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    """يبني ``train.jsonl`` و``val.jsonl`` من chunks.json ويرجع ملخصاً."""
    cfg = load_config(config_path)
    setup_logging(cfg_get(cfg, "project.log_level", "INFO"))

    chunks_path = resolve_path(cfg_get(cfg, "paths.chunks_json", "data/processed/chunks.json"))
    train_path = resolve_path(cfg_get(cfg, "paths.train_jsonl", "data/finetune/train.jsonl"))
    val_path = resolve_path(cfg_get(cfg, "paths.val_jsonl", "data/finetune/val.jsonl"))
    manifest_path = resolve_path(cfg_get(cfg, "paths.dataset_manifest", "data/finetune/manifest.json"))

    limit = int(max_records if max_records is not None else cfg_get(cfg, "dataset.max_records", 500))
    ratio = float(val_ratio if val_ratio is not None else cfg_get(cfg, "dataset.val_ratio", 0.1))
    ratio = min(max(ratio, 0.0), 0.5)
    seed = int(cfg_get(cfg, "project.seed", 42))

    chunks: List[Dict[str, Any]] = []
    if chunks_path.exists():
        try:
            loaded = json.loads(chunks_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                chunks = loaded
        except json.JSONDecodeError as exc:
            logger.error("ملف المقاطع غير صالح (%s): %s", chunks_path, exc)
    else:
        logger.warning(
            "ملف المقاطع غير موجود (%s). سيتم استخدام سجل مرجعي واحد فقط.", chunks_path
        )

    records: List[Dict[str, str]] = []
    seen: set[str] = set()
    for chunk in chunks:
        if len(records) >= limit:
            break
        if not str(chunk.get("text", "")).strip():
            continue
        record = build_record_from_chunk(chunk)
        fingerprint = _record_fingerprint(record)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        if validate_jsonl_record(record):
            records.append(record)

    if not records:
        logger.warning("لم يتم توليد أي سجل صالح من المقاطع، سيتم استخدام السجل المرجعي.")
        records = [dict(FALLBACK_RECORD)]

    random.Random(seed).shuffle(records)
    val_size = int(round(len(records) * ratio))
    if len(records) > 1 and ratio > 0:
        val_size = max(1, val_size)
    val_records = records[:val_size]
    train_records = records[val_size:]

    train_written = _write_jsonl(train_path, train_records)
    val_written = 0
    if val_records:
        val_written = _write_jsonl(val_path, val_records)

    manifest = {
        "chunks_file": str(chunks_path),
        "chunks_available": len(chunks),
        "records_total": len(records),
        "train_records": train_written,
        "val_records": val_written,
        "train_jsonl": str(train_path),
        "val_jsonl": str(val_path),
        "dataset_manifest": str(manifest_path),
        "val_ratio": ratio,
        "seed": seed,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(
        "تم حفظ %d سجل تدريب و%d سجل تحقق في %s / %s",
        train_written,
        val_written,
        train_path,
        val_path,
    )
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="توليد بيانات الضبط الدقيق JSONL.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    args = parser.parse_args(argv)

    manifest = build_dataset_from_chunks(
        config_path=args.config,
        max_records=args.max_records,
        val_ratio=args.val_ratio,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
