"""اختبارات مولد بيانات الضبط الدقيق والتحقق من JSONL."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.config_loader import load_config
from src.training.dataset_builder import (
    FALLBACK_RECORD,
    REQUIRED_OUTPUT_SECTIONS,
    build_dataset_from_chunks,
    build_record_from_chunk,
    validate_jsonl_record,
)
from tests.helpers import make_temp_config, make_temp_dir, sample_chunk, write_chunks


class ValidationTests(unittest.TestCase):
    def test_valid_record(self) -> None:
        self.assertTrue(validate_jsonl_record(dict(FALLBACK_RECORD)))

    def test_missing_field(self) -> None:
        record = dict(FALLBACK_RECORD)
        record.pop("input")
        self.assertFalse(validate_jsonl_record(record))

    def test_missing_section(self) -> None:
        record = dict(FALLBACK_RECORD)
        record["output"] = "1. الافتراضات\n2. القانون الأساسي من المبادئ الأولى"
        self.assertFalse(validate_jsonl_record(record))

    def test_empty_output(self) -> None:
        record = {"instruction": "س", "input": "م", "output": "   "}
        self.assertFalse(validate_jsonl_record(record))

    def test_all_required_sections_present_in_fallback(self) -> None:
        for section in REQUIRED_OUTPUT_SECTIONS:
            self.assertIn(section, FALLBACK_RECORD["output"])


class RecordBuilderTests(unittest.TestCase):
    def test_record_from_chunk_contains_reference(self) -> None:
        record = build_record_from_chunk(sample_chunk(page=7, source_file="control.pdf"))
        self.assertTrue(validate_jsonl_record(record))
        self.assertIn("control.pdf", record["output"])
        self.assertIn("صفحة 7", record["output"])
        self.assertIn("law", record["instruction"])


class DatasetBuildTests(unittest.TestCase):
    def test_build_writes_train_and_val(self) -> None:
        directory = make_temp_dir()
        config_path = make_temp_config(directory)
        cfg = load_config(config_path)
        chunks = [
            sample_chunk(chunk_id=f"c{i}", text=f"نص هندسي رقم {i} " * 20, page=i + 1)
            for i in range(12)
        ]
        write_chunks(directory / "data/processed/chunks.json", chunks)

        manifest = build_dataset_from_chunks(config_path=config_path, val_ratio=0.25)
        self.assertEqual(manifest["records_total"], 12)
        self.assertEqual(manifest["train_records"] + manifest["val_records"], 12)
        self.assertGreater(manifest["val_records"], 0)

        for key in ("train_jsonl", "val_jsonl", "dataset_manifest"):
            self.assertTrue(Path(manifest[key]).exists(), key)

        train_file = directory / "data/finetune/train.jsonl"
        lines = [json.loads(line) for line in train_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertTrue(lines)
        for record in lines:
            self.assertTrue(validate_jsonl_record(record))

    def test_fallback_when_no_chunks(self) -> None:
        directory = make_temp_dir()
        config_path = make_temp_config(directory)
        manifest = build_dataset_from_chunks(config_path=config_path)
        self.assertEqual(manifest["chunks_available"], 0)
        self.assertGreaterEqual(manifest["records_total"], 1)

    def test_deduplication(self) -> None:
        directory = make_temp_dir()
        config_path = make_temp_config(directory)
        same = sample_chunk(text="نص مكرر تماماً")
        write_chunks(directory / "data/processed/chunks.json", [same, dict(same, chunk_id="other")])
        manifest = build_dataset_from_chunks(config_path=config_path, val_ratio=0.0)
        self.assertEqual(manifest["records_total"], 1)


if __name__ == "__main__":
    unittest.main()
