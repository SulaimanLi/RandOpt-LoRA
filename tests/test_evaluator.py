from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.evaluation.evaluator import UnifiedEvaluator
from tests.helpers import build_test_config


class EvaluatorTest(unittest.TestCase):
    def test_evaluator_compare_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = build_test_config(Path(tmp_dir))
            report = UnifiedEvaluator(config).compare_models()
            self.assertIn("baseline", report["models"])
            self.assertTrue(Path(report["output_path"]).exists())

    def test_evaluator_handles_empty_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = build_test_config(Path(tmp_dir))
            empty_path = Path(tmp_dir) / "data" / "empty.jsonl"
            empty_path.parent.mkdir(parents=True, exist_ok=True)
            empty_path.write_text("", encoding="utf-8")
            config.data.source_mode = "raw"
            config.data.source_jsonl = str(empty_path)
            config.data.generate_mock_if_missing = False

            report = UnifiedEvaluator(config).compare_models()
            self.assertEqual(report["sample_count"], 0)
            self.assertEqual(report["models"]["baseline"]["aggregate"]["mean_total_reward"], 0.0)


if __name__ == "__main__":
    unittest.main()
