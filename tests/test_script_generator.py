from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.dataset.preparation import DatasetPreparer
from randopt_lora.evaluation.reward import RewardPipeline
from randopt_lora.generation.script_generator import build_image_generator
from randopt_lora.inference.service import InferenceService
from tests.helpers import build_test_config


class ScriptGeneratorTest(unittest.TestCase):
    def test_script_image_generator_creates_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = build_test_config(Path(tmp_dir))
            config.generation.backend = "script"
            config.generation.script_path = str(Path(__file__).resolve().parents[1] / "scripts" / "mock_image_generator_script.py")
            config.generation.output_dir = str(Path(tmp_dir) / "outputs" / "script_images")

            sample = DatasetPreparer(config).prepare()["enriched_samples"][0]
            prediction = InferenceService(config, model_variant="sft").infer(sample.user_input)
            artifact = build_image_generator(config.generation).generate(sample, prediction, candidate_id="unit")

            self.assertTrue(Path(artifact.image_ref).exists())
            self.assertEqual(artifact.metadata["runner_backend"], "script")

            reward_result = RewardPipeline(
                config.reward,
                image_generator=build_image_generator(config.generation),
            ).evaluate_sample(sample, prediction, candidate_id="unit", adapter_path="mock://adapter")
            self.assertTrue(Path(reward_result.metadata["artifact_ref"]).exists())

    def test_script_image_generator_accepts_relative_output_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            script_path = tmp_path / "relative_script.py"
            script_path.write_text(
                (
                    "import argparse, json\n"
                    "from pathlib import Path\n"
                    "parser = argparse.ArgumentParser()\n"
                    "parser.add_argument('--request-json', required=True)\n"
                    "parser.add_argument('--output-json', required=True)\n"
                    "args = parser.parse_args()\n"
                    "Path('relative.png').write_bytes(b'png')\n"
                    "Path(args.output_json).write_text(json.dumps({'image_path': 'relative.png'}), encoding='utf-8')\n"
                ),
                encoding="utf-8",
            )
            config = build_test_config(tmp_path)
            config.generation.backend = "script"
            config.generation.script_path = str(script_path)
            config.generation.script_workdir = str(tmp_path)
            config.generation.fallback_to_mock_if_unavailable = False

            sample = DatasetPreparer(config).prepare()["enriched_samples"][0]
            prediction = InferenceService(config, model_variant="sft").infer(sample.user_input)
            artifact = build_image_generator(config.generation).generate(sample, prediction, candidate_id="unit")
            self.assertTrue(Path(artifact.image_ref).is_absolute())
            self.assertTrue(Path(artifact.image_ref).exists())

    def test_script_image_generator_falls_back_on_invalid_response_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            script_path = tmp_path / "invalid_response.py"
            script_path.write_text(
                (
                    "import argparse\n"
                    "from pathlib import Path\n"
                    "parser = argparse.ArgumentParser()\n"
                    "parser.add_argument('--request-json', required=True)\n"
                    "parser.add_argument('--output-json', required=True)\n"
                    "args = parser.parse_args()\n"
                    "Path(args.output_json).write_text('{bad', encoding='utf-8')\n"
                ),
                encoding="utf-8",
            )
            config = build_test_config(tmp_path)
            config.generation.backend = "script"
            config.generation.script_path = str(script_path)
            config.generation.fallback_to_mock_if_unavailable = True

            sample = DatasetPreparer(config).prepare()["enriched_samples"][0]
            prediction = InferenceService(config, model_variant="sft").infer(sample.user_input)
            artifact = build_image_generator(config.generation).generate(sample, prediction, candidate_id="unit")
            self.assertEqual(artifact.metadata["runner_backend"], "mock_fallback")
            self.assertIn("invalid response JSON", artifact.metadata["fallback_reason"])


if __name__ == "__main__":
    unittest.main()
