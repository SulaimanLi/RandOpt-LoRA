from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.dataset.preparation import DatasetPreparer
from tests.helpers import build_test_config


class ProcessedLoadingTest(unittest.TestCase):
    def test_processed_source_preserves_reference_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = build_test_config(Path(tmp_dir))
            preparer = DatasetPreparer(config)
            preparer.prepare()

            config.data.source_mode = "processed"
            config.data.source_jsonl = str(Path(config.paths.processed_dir) / "test.jsonl")
            samples = DatasetPreparer(config).load_source_samples()
            self.assertEqual(len(samples), 1)
            self.assertIsNotNone(samples[0].reference_output)
            self.assertTrue(samples[0].reference_output.prompt)


if __name__ == "__main__":
    unittest.main()
