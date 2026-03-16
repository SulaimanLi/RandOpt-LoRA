from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.training.sft import SFTLoRARunner
from tests.helpers import build_test_config


class TrainingTest(unittest.TestCase):
    def test_sft_dry_run_outputs_mock_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = build_test_config(Path(tmp_dir))
            summary = SFTLoRARunner(config).run()
            self.assertTrue(Path(summary["adapter_path"]).exists())


if __name__ == "__main__":
    unittest.main()
