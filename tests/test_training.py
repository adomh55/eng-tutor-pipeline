"""اختبارات وحدة التدريب (بدون GPU أو تنزيل نموذج)."""

from __future__ import annotations

import json
import unittest

from src.training.dataset_builder import build_dataset_from_chunks
from src.training.train_qlora import format_record, load_jsonl, plan_training, train_qlora
from tests.helpers import make_temp_config, make_temp_dir, sample_chunk, write_chunks


class FormatRecordTests(unittest.TestCase):
    def test_prompt_structure(self) -> None:
        formatted = format_record(
            {"instruction": "اشرح قانون أوم", "input": "دارة خطية", "output": "1. الافتراضات: ..."}
        )
        self.assertIn("### Instruction:", formatted["text"])
        self.assertIn("### Input:", formatted["text"])
        self.assertIn("### Response:", formatted["text"])
        self.assertIn("اشرح قانون أوم", formatted["text"])

    def test_missing_fields_do_not_crash(self) -> None:
        self.assertIn("### Response:", format_record({})["text"])


class PlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = make_temp_dir()
        self.config_path = make_temp_config(self.directory)

    def test_plan_without_dataset_reports_warning(self) -> None:
        plan = plan_training(self.config_path)
        self.assertFalse(plan["train_jsonl_exists"])
        self.assertIn("warning", plan)
        self.assertEqual(plan["lora_r"], 16)
        self.assertEqual(plan["lora_alpha"], 32)

    def test_dry_run_after_dataset_build(self) -> None:
        write_chunks(
            self.directory / "data/processed/chunks.json",
            [
                sample_chunk(chunk_id=f"c{i}", text=f"نص هندسي رقم {i} " * 5, page=i + 1)
                for i in range(6)
            ],
        )
        build_dataset_from_chunks(config_path=self.config_path, val_ratio=0.2)
        plan = train_qlora(config_path=self.config_path, dry_run=True)
        self.assertEqual(plan["train_records"], 5)
        self.assertEqual(plan["val_records"], 1)
        self.assertTrue(plan["train_jsonl_exists"])
        self.assertNotIn("warning", plan)

    def test_training_without_dataset_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            train_qlora(config_path=self.config_path, dry_run=False)


class LoadJsonlTests(unittest.TestCase):
    def test_invalid_lines_are_skipped(self) -> None:
        directory = make_temp_dir()
        path = directory / "train.jsonl"
        good = {
            "instruction": "س",
            "input": "م",
            "output": (
                "1. الافتراضات\n2. القانون الأساسي من المبادئ الأولى\n"
                "3. خطوات الاشتقاق أو الحل\n4. التحقق العددي/الحدودي\n5. المرجع"
            ),
        }
        path.write_text(
            json.dumps(good, ensure_ascii=False) + "\n" + "not json\n", encoding="utf-8"
        )
        records = load_jsonl(path, "التدريب")
        self.assertEqual(len(records), 1)

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_jsonl(make_temp_dir() / "missing.jsonl", "التدريب")


if __name__ == "__main__":
    unittest.main()
