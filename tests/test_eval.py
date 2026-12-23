"""اختبارات سكريبت التقييم الآلي."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.eval.evaluate import TEST_CASES, run_evaluation
from tests.helpers import make_temp_config, make_temp_dir, sample_chunk, write_chunks


class EvaluationTests(unittest.TestCase):
    def test_evaluation_writes_report_and_metrics(self) -> None:
        directory = make_temp_dir()
        config_path = make_temp_config(directory)

        metrics = run_evaluation(config_path=config_path)
        self.assertEqual(metrics.total_cases, len(TEST_CASES))
        for rate in (
            metrics.output_accuracy_rate,
            metrics.step_validity_rate,
            metrics.citation_grounding_rate,
            metrics.hallucination_rate,
        ):
            self.assertGreaterEqual(rate, 0.0)
            self.assertLessEqual(rate, 1.0)
        self.assertAlmostEqual(
            metrics.hallucination_rate, 1.0 - metrics.output_accuracy_rate, places=6
        )
        self.assertEqual(metrics.retriever_mode, "none")

        report = Path(metrics.report_path)
        self.assertTrue(report.exists())
        payload = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(payload["total_cases"], len(TEST_CASES))
        self.assertEqual(len(payload["details"]), len(TEST_CASES))
        for category in ("derivation", "numeric", "missing_inputs"):
            self.assertIn(category, payload["categories"])

    def test_all_three_categories_behave_as_expected(self) -> None:
        directory = make_temp_dir()
        config_path = make_temp_config(directory)
        metrics = run_evaluation(config_path=config_path)
        for category, stats in metrics.categories.items():
            self.assertEqual(stats["passed"], stats["total"], category)

    def test_bm25_retriever_is_used_when_chunks_exist(self) -> None:
        directory = make_temp_dir()
        config_path = make_temp_config(directory)
        write_chunks(
            directory / "data/processed/chunks.json",
            [sample_chunk(chunk_id="c1", text="قانون أوم: V = I * R في مقاومة خطية.", page=2)],
        )
        metrics = run_evaluation(config_path=config_path)
        self.assertEqual(metrics.retriever_mode, "bm25")
        self.assertGreater(metrics.citation_grounding_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
