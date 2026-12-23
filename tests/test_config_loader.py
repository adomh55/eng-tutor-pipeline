"""اختبارات وحدة تحميل الإعدادات."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.config_loader import (
    PROJECT_ROOT,
    ConfigError,
    cfg_get,
    ensure_directories,
    load_config,
    require,
    resolve_path,
    setup_logging,
)
from tests.helpers import make_temp_config, make_temp_dir


class ConfigLoaderTests(unittest.TestCase):
    def test_load_default_config(self) -> None:
        cfg = load_config()
        self.assertEqual(cfg["project"]["name"], "eng_tutor_pipeline")
        for key in ("paths", "ingestion", "rag", "verifier", "training", "agent"):
            self.assertIn(key, cfg)
        self.assertIn("system_prompt", cfg["agent"])

    def test_missing_config_raises(self) -> None:
        missing = Path(tempfile.gettempdir()) / "definitely_missing_config.yaml"
        with self.assertRaises(FileNotFoundError):
            load_config(missing)

    def test_invalid_config_raises(self) -> None:
        directory = make_temp_dir()
        bad = directory / "bad.yaml"
        bad.write_text("- عنصر\n- عنصر\n", encoding="utf-8")
        with self.assertRaises(ConfigError):
            load_config(bad)

    def test_resolve_path_relative_to_project_root(self) -> None:
        resolved = resolve_path("data/raw")
        self.assertTrue(resolved.is_absolute())
        self.assertEqual(resolved, PROJECT_ROOT / "data/raw")
        # مسار مطلق حقيقي متوافق مع كل الأنظمة بدل "/tmp/absolute_path"
        absolute = Path(tempfile.gettempdir()) / "absolute_path"
        self.assertTrue(absolute.is_absolute())
        self.assertEqual(resolve_path(str(absolute)).resolve(), absolute.resolve())

    def test_cfg_get_and_require(self) -> None:
        cfg = load_config()
        self.assertEqual(cfg_get(cfg, "rag.top_k_final"), 4)
        self.assertEqual(cfg_get(cfg, "rag.does_not_exist", "fallback"), "fallback")
        with self.assertRaises(ConfigError):
            require(cfg, "rag.does_not_exist")

    def test_ensure_directories_and_logging(self) -> None:
        directory = make_temp_dir()
        config_path = make_temp_config(directory)
        cfg = load_config(config_path)
        created = ensure_directories(cfg)
        self.assertTrue(created)
        self.assertTrue((directory / "data/raw").is_dir())
        self.assertTrue((directory / "data/processed/figures").is_dir())
        setup_logging("INFO")
        setup_logging("DEBUG")  # يجب أن يكون آمناً عند التكرار


if __name__ == "__main__":
    unittest.main()
