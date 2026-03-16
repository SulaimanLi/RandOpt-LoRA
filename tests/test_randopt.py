from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.randopt.search import LoRACandidate, RandOptRunner
from randopt_lora.training.sft import SFTLoRARunner
from tests.helpers import build_test_config


class RandOptTest(unittest.TestCase):
    def test_randopt_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = build_test_config(Path(tmp_dir))
            SFTLoRARunner(config).run()
            summary = RandOptRunner(config).run()
            self.assertTrue(Path(summary["best_adapter_path"]).exists())

    def test_export_best_checkpoint_accepts_directory_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = build_test_config(Path(tmp_dir))
            adapter_dir = Path(tmp_dir) / "adapter_dir"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

            exported_path = RandOptRunner(config)._export_best_checkpoint(
                LoRACandidate(
                    candidate_id="dir-candidate",
                    adapter_path=str(adapter_dir),
                    iteration=1,
                    parent_adapter_path=None,
                    noise_scale=0.08,
                    target_modules=[],
                )
            )
            self.assertTrue(Path(exported_path).is_dir())
            self.assertTrue((Path(exported_path) / "adapter_config.json").exists())


if __name__ == "__main__":
    unittest.main()
