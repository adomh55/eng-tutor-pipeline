"""اختبارات سكريبت التهيئة setup_project.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import setup_project  # noqa: E402

from tests.helpers import make_temp_dir  # noqa: E402


class SetupProjectTests(unittest.TestCase):
    def test_check_mode_does_not_create_files(self) -> None:
        directory = make_temp_dir()
        code = setup_project.main(["--root", str(directory), "--check"])
        self.assertIn(code, (0, 1))
        self.assertFalse((directory / "data").exists())

    def test_structure_creation_is_idempotent(self) -> None:
        directory = make_temp_dir()
        first = setup_project.main(["--root", str(directory)])
        self.assertEqual(first, 0)
        for relative in setup_project.DIRECTORIES:
            self.assertTrue((directory / relative).is_dir(), relative)
        self.assertTrue((directory / "data/raw/.gitkeep").exists())

        second = setup_project.main(["--root", str(directory)])
        self.assertEqual(second, 0)

    def test_create_structure_helper_returns_created_items(self) -> None:
        directory = make_temp_dir()
        created = setup_project.create_structure(directory)
        self.assertTrue(created)
        self.assertEqual(setup_project.create_structure(directory), [])


if __name__ == "__main__":
    unittest.main()
