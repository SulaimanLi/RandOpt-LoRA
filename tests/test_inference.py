from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.dataset.schemas import UserInputSample
from randopt_lora.dataset.preparation import DatasetPreparer
from randopt_lora.inference.predictor import TransformersPredictor
from randopt_lora.inference.service import InferenceService
from tests.helpers import build_test_config


class InferenceTest(unittest.TestCase):
    def test_infer_returns_strict_json_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = build_test_config(Path(tmp_dir))
            service = InferenceService(config, model_variant="randopt")
            sample = UserInputSample(
                sample_id="infer-1",
                user_request={"scene_type": "活动海报", "keywords": ["春日大促"]},
                summary="为饮品品牌做活动海报",
                keywords=["春日大促"],
                source="unit",
            )
            payload = service.infer_to_dict(sample)
            self.assertEqual(sorted(payload.keys()), ["negative_prompt", "prompt"])

    def test_key_consume_baseline_does_not_leak_keyword_from_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = build_test_config(Path(tmp_dir))
            raw_path = Path(tmp_dir) / "data" / "key_consume.jsonl"
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(
                '{"key_consumption_scenarios":"路边摊位","key_commodities":["牛肉粿条汤"],"keywords":"深夜续命汤"}\n',
                encoding="utf-8",
            )
            config.data.source_mode = "raw"
            config.data.source_jsonl = str(raw_path)
            prepared = DatasetPreparer(config).prepare()
            sample = prepared["enriched_samples"][0]
            payload = InferenceService(config, model_variant="baseline").infer_to_dict(sample.user_input)
            self.assertNotIn("深夜续命汤", sample.user_input.summary)
            self.assertNotIn("深夜续命汤", payload["prompt"])
            self.assertEqual(len(prepared["training_splits"]["train"]), 1)

    def test_transformers_json_extraction_ignores_prompt_prefix(self) -> None:
        predictor = TransformersPredictor.__new__(TransformersPredictor)
        payload = predictor._extract_json(
            'user {"sample_id":"1","keywords":["a"]}\nassistant {"prompt":"ok","negative_prompt":""}'
        )
        self.assertEqual(payload["prompt"], "ok")
        self.assertEqual(sorted(payload.keys()), ["negative_prompt", "prompt"])

    def test_inference_service_resolves_variant_adapter_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = build_test_config(Path(tmp_dir))
            sft_adapter = Path(config.sft.output_dir) / "mock_adapter.json"
            sft_adapter.parent.mkdir(parents=True, exist_ok=True)
            sft_adapter.write_text("{}", encoding="utf-8")
            randopt_adapter = Path(config.randopt.output_dir) / "best_adapter.json"
            randopt_adapter.parent.mkdir(parents=True, exist_ok=True)
            randopt_adapter.write_text("{}", encoding="utf-8")
            config.inference.variant_adapter_paths = {
                "sft": str(sft_adapter),
                "randopt": str(randopt_adapter),
            }

            self.assertIsNone(InferenceService(config, model_variant="baseline").adapter_path)
            self.assertEqual(InferenceService(config, model_variant="sft").adapter_path, str(sft_adapter))
            self.assertEqual(InferenceService(config, model_variant="randopt").adapter_path, str(randopt_adapter))


if __name__ == "__main__":
    unittest.main()
