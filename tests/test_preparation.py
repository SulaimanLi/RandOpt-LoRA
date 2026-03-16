from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.annotation.auto_annotator import AutoAnnotator
from randopt_lora.dataset.preparation import DatasetPreparer
from randopt_lora.dataset.schemas import EvaluationSample, PromptOutput, UserInputSample
from tests.helpers import build_test_config


class PreparationTest(unittest.TestCase):
    def test_prepare_exports_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = build_test_config(Path(tmp_dir))
            result = DatasetPreparer(config).prepare()
            self.assertTrue(Path(result["stats_path"]).exists())
            self.assertGreaterEqual(sum(len(items) for items in result["training_splits"].values()), 3)
            self.assertTrue(Path(config.paths.processed_dir, "train.jsonl").exists())

    def test_split_bucket_by_source_is_applied(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = build_test_config(Path(tmp_dir))
            annotator = AutoAnnotator()
            samples = []
            for index, source in enumerate(["alpha", "alpha", "alpha", "beta", "beta", "beta"]):
                user_input = UserInputSample(
                    sample_id=f"sample-{index}",
                    user_request={"scene_type": "海报"},
                    summary="测试分桶",
                    source=source,
                )
                annotation = annotator.annotate(user_input=user_input, system_prompt_text="system")
                annotation.difficulty_bucket = "easy"
                samples.append(
                    EvaluationSample(
                        sample_id=user_input.sample_id,
                        user_input=user_input,
                        reference_output=PromptOutput(prompt="p", negative_prompt="n"),
                        annotation=annotation,
                    )
                )

            default_split = DatasetPreparer(config).split_samples(samples)
            config.data.split.bucket_by = "source"
            source_split = DatasetPreparer(config).split_samples(samples)
            self.assertEqual(len(default_split["test"]), 1)
            self.assertEqual(len(source_split["test"]), 2)


if __name__ == "__main__":
    unittest.main()
