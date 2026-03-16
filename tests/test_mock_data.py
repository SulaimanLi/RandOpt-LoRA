from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.dataset.mock_data import MockDataGenerator
from randopt_lora.utils.jsonl import read_jsonl


class MockDataTest(unittest.TestCase):
    def test_mock_generation_exports_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "mock.jsonl"
            bundle = MockDataGenerator(seed=7).export(str(output_path), count=5)
            records = read_jsonl(output_path)
            self.assertEqual(len(bundle.samples), 5)
            self.assertEqual(len(records), 5)


if __name__ == "__main__":
    unittest.main()
