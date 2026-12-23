"""أدوات مشتركة للاختبارات: إعدادات مؤقتة ومقاطع تجريبية."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def base_config() -> Dict[str, Any]:
    """يقرأ config.yaml الحقيقي كنقطة بداية."""
    return yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))


def make_temp_config(root: Path, **overrides: Any) -> Path:
    """ينشئ config.yaml مؤقتاً بمسارات داخل ``root`` ويرجع مساره."""
    cfg = base_config()
    base = Path(root)
    cfg["paths"] = dict(cfg.get("paths", {}))
    cfg["paths"].update(
        {
            "raw_dir": str(base / "data/raw"),
            "processed_dir": str(base / "data/processed"),
            "finetune_dir": str(base / "data/finetune"),
            "chroma_dir": str(base / "data/processed/chroma_db"),
            "chunks_json": str(base / "data/processed/chunks.json"),
            "index_manifest": str(base / "data/processed/index_manifest.json"),
            "train_jsonl": str(base / "data/finetune/train.jsonl"),
            "val_jsonl": str(base / "data/finetune/val.jsonl"),
            "dataset_manifest": str(base / "data/finetune/manifest.json"),
            "eval_report": str(base / "data/processed/eval_report.json"),
            "lora_output_dir": str(base / "artifacts/qlora_adapter"),
        }
    )
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key] = {**cfg[key], **value}
        else:
            cfg[key] = value

    (base / "data/raw").mkdir(parents=True, exist_ok=True)
    (base / "data/processed").mkdir(parents=True, exist_ok=True)
    (base / "data/finetune").mkdir(parents=True, exist_ok=True)

    target = base / "config.yaml"
    target.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return target


def sample_chunk(
    chunk_id: str = "signals_p1_c0",
    text: str = "قانون أوم: V = I * R في مقاومة خطية.",
    page: int = 1,
    content_type: str = "law",
    source_file: str = "signals.pdf",
    chapter: str = "Chapter 1",
    course: str = "Signals_and_Systems",
    figures: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "course": course,
        "source_file": source_file,
        "chapter": chapter,
        "page": page,
        "content_type": content_type,
        "text": text,
        "figures": figures or [],
    }


def write_chunks(path: Path, chunks: Iterable[Dict[str, Any]]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(list(chunks), ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def make_temp_dir() -> Path:
    """مجلد مؤقت يُنظَّف تلقائياً عند انتهاء العملية."""
    return Path(tempfile.mkdtemp(prefix="eng_tutor_test_"))
