from __future__ import annotations

from statistics import mean
from typing import Any

from randopt_lora.config import RuntimeConfig
from randopt_lora.dataset.preparation import DatasetPreparer
from randopt_lora.dataset.schemas import EvaluationSample
from randopt_lora.evaluation.reward import RewardPipeline
from randopt_lora.generation.script_generator import build_image_generator
from randopt_lora.inference.service import InferenceService
from randopt_lora.utils.jsonl import write_json
from randopt_lora.utils.logging import get_logger

LOGGER = get_logger(__name__)


class UnifiedEvaluator:
    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self.reward_pipeline = RewardPipeline(
            config.reward,
            image_generator=build_image_generator(config.generation),
        )

    def load_eval_samples(self) -> list[EvaluationSample]:
        prepared = DatasetPreparer(self.config).prepare()
        samples = prepared["enriched_samples"]
        return samples[: self.config.evaluation.max_samples]

    @staticmethod
    def _empty_aggregate() -> dict[str, float]:
        return {
            "json_valid_rate": 0.0,
            "rule_violation_rate": 0.0,
            "abc_coverage_rate": 0.0,
            "template_rate": 0.0,
            "ocr_hit_rate": 0.0,
            "keyword_hit_rate": 0.0,
            "carrier_match_rate": 0.0,
            "random_text_rate": 0.0,
            "ip_violation_rate": 0.0,
            "mean_text_reward": 0.0,
            "mean_image_reward": 0.0,
            "mean_total_reward": 0.0,
        }

    def evaluate_model(self, model_variant: str, samples: list[EvaluationSample]) -> dict[str, Any]:
        service = InferenceService(self.config, model_variant=model_variant)
        sample_reports: list[dict[str, Any]] = []
        reward_results = []
        for sample in samples:
            prediction, error_message = service.try_infer(sample.user_input)
            reward_result = self.reward_pipeline.evaluate_sample(
                sample,
                prediction,
                candidate_id=model_variant,
                adapter_path=service.adapter_path or "mock://adapter",
                error_message=error_message,
            )
            reward_results.append(reward_result)
            sample_reports.append(
                {
                    "sample_id": sample.sample_id,
                    "prediction": prediction.to_dict() if prediction else None,
                    "error": error_message,
                    "reward": reward_result.to_dict(),
                }
            )

        aggregated = self._empty_aggregate()
        if reward_results:
            aggregated = {
                "json_valid_rate": round(mean(item.metric_scores["json_validity"] for item in reward_results), 4),
                "rule_violation_rate": round(
                    1.0 - mean(
                        item.metric_scores["constraint_satisfaction"] * item.metric_scores["strict_keys_only"]
                        for item in reward_results
                    ),
                    4,
                ),
                "abc_coverage_rate": round(mean(item.metric_scores["abc_coverage"] for item in reward_results), 4),
                "template_rate": round(1.0 - mean(item.metric_scores["non_redundancy"] for item in reward_results), 4),
                "ocr_hit_rate": round(mean(item.metric_scores["ocr_hit_rate"] for item in reward_results), 4),
                "keyword_hit_rate": round(mean(item.metric_scores["keyword_hit_rate"] for item in reward_results), 4),
                "carrier_match_rate": round(mean(item.metric_scores["keyword_carrier_match"] for item in reward_results), 4),
                "random_text_rate": round(mean(item.metric_scores["random_text_rate"] for item in reward_results), 4),
                "ip_violation_rate": round(1.0 - mean(item.metric_scores["ip_consistency"] for item in reward_results), 4),
                "mean_text_reward": round(mean(item.text_reward for item in reward_results), 4),
                "mean_image_reward": round(mean(item.image_reward for item in reward_results), 4),
                "mean_total_reward": round(mean(item.total_reward for item in reward_results), 4),
            }
        return {
            "model_variant": model_variant,
            "adapter_path": service.adapter_path,
            "aggregate": aggregated,
            "samples": sample_reports,
        }

    def compare_models(self) -> dict[str, Any]:
        samples = self.load_eval_samples()
        reports = {
            variant: self.evaluate_model(variant, samples)
            for variant in self.config.evaluation.comparison_models
        }
        comparison = {
            "project_name": self.config.project_name,
            "sample_count": len(samples),
            "models": reports,
        }
        output_path = write_json(self.config.evaluation.output_path, comparison)
        LOGGER.info("Wrote evaluation report to %s", output_path)
        comparison["output_path"] = str(output_path)
        return comparison
