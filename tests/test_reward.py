from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.dataset.preparation import DatasetPreparer
from randopt_lora.evaluation.reward import RewardPipeline
from randopt_lora.inference.service import InferenceService
from tests.helpers import build_test_config


class RewardPipelineTest(unittest.TestCase):
    def test_reward_pipeline_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = build_test_config(Path(tmp_dir))
            prepared = DatasetPreparer(config).prepare()
            sample = prepared["enriched_samples"][0]
            prediction = InferenceService(config, model_variant="sft").infer(sample.user_input)
            result = RewardPipeline(config.reward).evaluate_sample(sample, prediction, candidate_id="unit", adapter_path="mock://adapter")
            self.assertGreaterEqual(result.total_reward, 0.0)
            self.assertIn("scene_richness", result.metric_scores)


if __name__ == "__main__":
    unittest.main()
