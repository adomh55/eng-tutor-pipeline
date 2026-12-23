"""تشغيل كل اختبارات الدخان معاً.

    python -m tests.run_all
    python tests/run_all.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    loader = unittest.TestLoader()
    suite = loader.discover(
        start_dir=str(project_root / "tests"),
        pattern="test_*.py",
        top_level_dir=str(project_root),
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)

    print()
    print(f"عدد الاختبارات: {result.testsRun}")
    print(f"أخطاء: {len(result.errors)} | إخفاقات: {len(result.failures)} | متخطاة: {len(result.skipped)}")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
