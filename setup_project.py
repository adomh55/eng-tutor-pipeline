#!/usr/bin/env python3
"""تهيئة هيكل المشروع: ينشئ المجلدات الناقصة ويفحص المتطلبات.

التشغيل:
    python setup_project.py            # ينشئ الهيكل داخل مجلد المشروع
    python setup_project.py --check    # فحص المتطلبات فقط دون إنشاء شيء
    python setup_project.py --root /path/to/project

السكربت آمن للتشغيل المتكرر ولا يحذف أو يستبدل أي ملف موجود.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Dict, List, Sequence

#: مجلدات المشروع المطلوبة.
DIRECTORIES: List[str] = [
    "data/raw",
    "data/processed",
    "data/processed/figures",
    "data/finetune",
    "artifacts",
    "src",
    "src/ingestion",
    "src/rag",
    "src/verifier",
    "src/training",
    "src/agent",
    "src/eval",
    "app",
    "tests",
]

#: ملفات الحفاظ على المجلدات الفارغة داخل git.
KEEP_FILES: Dict[str, str] = {
    "data/raw/.gitkeep": "ضع ملفات PDF هنا (كتب، محاضرات، شيتات محلولة).\n",
    "data/processed/.gitkeep": "مخرجات الاستخراج والفهرسة تُكتب هنا.\n",
    "data/finetune/.gitkeep": "ملفات JSONL للتدريب تُكتب هنا.\n",
}

#: اسم الوحدة -> اسم حزمة pip.
DEPENDENCIES: Dict[str, str] = {
    "yaml": "pyyaml",
    "numpy": "numpy",
    "sympy": "sympy",
    "fitz": "pymupdf",
    "rank_bm25": "rank-bm25",
    "chromadb": "chromadb",
    "sentence_transformers": "sentence-transformers",
    "torch": "torch",
    "transformers": "transformers",
    "datasets": "datasets",
    "peft": "peft",
    "fastapi": "fastapi",
    "pydantic": "pydantic",
}

#: الحزم التي لا يعمل المشروع الأساسي بدونها.
CORE_DEPENDENCIES = ("yaml", "numpy", "sympy")

NEXT_STEPS = """
الخطوات التالية بالترتيب:
  1) ضع ملفات PDF في data/raw/
  2) python -m src.ingestion.pdf_ingest --config config.yaml
  3) python -m src.rag.hybrid_retriever --query "تحويل لابلاس"      (اختياري: فحص الاسترجاع)
  4) python -m src.training.dataset_builder --config config.yaml
  5) python -m src.training.train_qlora --config config.yaml --dry-run   ثم بدون --dry-run على GPU
  6) python -m src.eval.evaluate --config config.yaml
  7) uvicorn app.main:app --host 127.0.0.1 --port 8000
"""


def create_structure(root: Path) -> List[str]:
    """ينشئ المجلدات وملفات .gitkeep الناقصة ويرجع ما تم إنشاؤه."""
    created: List[str] = []
    for relative in DIRECTORIES:
        directory = root / relative
        if not directory.exists():
            directory.mkdir(parents=True, exist_ok=True)
            created.append(str(directory))
    for relative, content in KEEP_FILES.items():
        keep_file = root / relative
        if not keep_file.exists():
            keep_file.parent.mkdir(parents=True, exist_ok=True)
            keep_file.write_text(content, encoding="utf-8")
            created.append(str(keep_file))
    return created


def check_dependencies() -> Dict[str, bool]:
    """يتحقق من وجود كل الحزم المطلوبة بدون استيرادها بالكامل."""
    status: Dict[str, bool] = {}
    for module in DEPENDENCIES:
        try:
            importlib.import_module(module)
        except Exception:
            status[module] = False
        else:
            status[module] = True
    return status


def print_dependency_report(status: Dict[str, bool]) -> bool:
    """يطبع حالة الحزم، ويرجع True إذا كانت الحزم الأساسية متوفرة."""
    missing = [DEPENDENCIES[module] for module, ok in status.items() if not ok]
    for module, ok in status.items():
        mark = "موجود" if ok else "مفقود"
        print(f"  [{mark}] {DEPENDENCIES[module]} ({module})")
    core_ok = all(status.get(module, False) for module in CORE_DEPENDENCIES)
    if missing:
        print("\nحزم مفقودة. للتثبيت الكامل:")
        print("  pip install -r requirements.txt")
    if not core_ok:
        print("تنبيه: الحزم الأساسية ناقصة، لن تعمل الوحدات الأساسية قبل تثبيتها.")
    return core_ok


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="تهيئة هيكل مشروع Engineering Tutor Pipeline.")
    parser.add_argument("--root", default=None, help="جذر المشروع (افتراضي: مجلد هذا السكربت)")
    parser.add_argument("--check", action="store_true", help="فحص المتطلبات فقط")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent
    print(f"جذر المشروع: {root}")

    if not args.check:
        created = create_structure(root)
        if created:
            print(f"تم إنشاء {len(created)} عنصراً:")
            for item in created:
                print(f"  + {item}")
        else:
            print("الهيكل مكتمل مسبقاً، لا يوجد ما يجب إنشاؤه.")

    config_path = root / "config.yaml"
    if config_path.exists():
        print(f"ملف الإعدادات موجود: {config_path}")
    else:
        print(f"تنبيه: ملف الإعدادات غير موجود: {config_path}")

    print("\nحالة المتطلبات:")
    core_ok = print_dependency_report(check_dependencies())

    if not args.check:
        print(NEXT_STEPS)

    return 0 if core_ok else 1


if __name__ == "__main__":
    sys.exit(main())
