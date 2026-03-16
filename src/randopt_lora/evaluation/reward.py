from __future__ import annotations

import json
from typing import Any

from randopt_lora.config import RewardConfig
from randopt_lora.dataset.schemas import EvaluationSample, PromptOutput, RandOptRewardResult
from randopt_lora.generation.interfaces import (
    CompositionJudge,
    ImageGenerator,
    OCRJudge,
    VLMJudge,
    build_mock_generation_stack,
)


def parse_model_output(raw_output: str | dict[str, Any] | PromptOutput) -> PromptOutput:
    if isinstance(raw_output, PromptOutput):
        return raw_output
    if isinstance(raw_output, dict):
        return PromptOutput.from_dict(raw_output)
    payload = json.loads(raw_output)
    return PromptOutput.from_dict(payload)


class TextRewardScorer:
    def __init__(self, config: RewardConfig) -> None:
        self.config = config

    def score(
        self,
        sample: EvaluationSample,
        prediction: PromptOutput | None,
        *,
        error_message: str | None = None,
    ) -> dict[str, Any]:
        metrics: dict[str, float] = {}
        notes: list[str] = []

        if prediction is None:
            metrics["json_validity"] = 0.0
            metrics["strict_keys_only"] = 0.0
            metrics["prompt_length"] = 0.0
            metrics["abc_coverage"] = 0.0
            metrics["constraint_satisfaction"] = 0.0
            metrics["non_redundancy"] = 0.0
            if error_message:
                notes.append(f"prediction_error:{error_message}")
            total = (
                metrics["json_validity"] * self.config.text.valid_json_weight
                + metrics["strict_keys_only"] * self.config.text.strict_keys_weight
                + metrics["prompt_length"] * self.config.text.prompt_length_weight
                + metrics["abc_coverage"] * self.config.text.abc_coverage_weight
                + metrics["constraint_satisfaction"] * self.config.text.constraint_violation_weight
                + metrics["non_redundancy"] * self.config.text.redundancy_penalty_weight
            )
            return {"score": round(total, 4), "metrics": metrics, "notes": notes}

        prompt = prediction.prompt

        metrics["json_validity"] = 1.0
        metrics["strict_keys_only"] = 1.0

        prompt_length = len(prompt)
        metrics["prompt_length"] = min(1.0, round(prompt_length / 180.0, 4))
        if prompt_length < 60:
            notes.append("prompt_too_short")

        annotation = sample.annotation
        abc_coverage = 0.45
        if annotation:
            if annotation.keyword_display_mode == "A_show":
                keyword_hits = sum(1 for keyword in sample.user_input.keywords if keyword in prompt)
                abc_coverage += 0.25 if keyword_hits else -0.1
                if annotation.natural_text_carriers and any(carrier.carrier_type in prompt or carrier.font_style in prompt for carrier in annotation.natural_text_carriers):
                    abc_coverage += 0.2
                if keyword_hits == 0:
                    notes.append("missing_visible_keyword")
            else:
                if all(keyword not in prompt for keyword in sample.user_input.keywords):
                    abc_coverage += 0.25
                if "无随机文字" in prompt or "干净" in prompt:
                    abc_coverage += 0.15
            clean_hits = sum(1 for region in annotation.clean_no_text_regions if region.region_name[:2] in prompt or "干净" in prompt)
            abc_coverage += min(0.15, 0.05 * clean_hits)
        metrics["abc_coverage"] = round(max(0.0, min(1.0, abc_coverage)), 4)

        must_avoid = []
        if isinstance(sample.user_input.user_request.get("must_avoid"), list):
            must_avoid.extend(sample.user_input.user_request["must_avoid"])
        must_avoid.extend(sample.user_input.metadata.get("must_avoid", []))
        violations = [token for token in must_avoid if token and token in prompt]
        metrics["constraint_satisfaction"] = 0.0 if violations else 1.0
        if violations:
            notes.append(f"constraint_violations:{','.join(violations)}")

        tokens = [token for token in prompt.replace("，", " ").replace("。", " ").split() if token]
        unique_ratio = len(set(tokens)) / max(len(tokens), 1)
        repetition_penalty = max(0.0, 1.0 - unique_ratio)
        template_penalty = 0.25 if prompt.count("高质量") > 1 else 0.0
        metrics["non_redundancy"] = round(max(0.0, 1.0 - repetition_penalty - template_penalty), 4)
        if metrics["non_redundancy"] < 0.6:
            notes.append("template_like_output")

        total = (
            metrics["json_validity"] * self.config.text.valid_json_weight
            + metrics["strict_keys_only"] * self.config.text.strict_keys_weight
            + metrics["prompt_length"] * self.config.text.prompt_length_weight
            + metrics["abc_coverage"] * self.config.text.abc_coverage_weight
            + metrics["constraint_satisfaction"] * self.config.text.constraint_violation_weight
            + metrics["non_redundancy"] * self.config.text.redundancy_penalty_weight
        )

        return {"score": round(total, 4), "metrics": metrics, "notes": notes}


class ImageRewardScorer:
    def __init__(
        self,
        config: RewardConfig,
        image_generator: ImageGenerator | None = None,
        ocr_judge: OCRJudge | None = None,
        vlm_judge: VLMJudge | None = None,
        composition_judge: CompositionJudge | None = None,
    ) -> None:
        self.config = config
        default_image_generator, default_ocr_judge, default_vlm_judge, default_composition_judge = build_mock_generation_stack()
        self.image_generator = image_generator or default_image_generator
        self.ocr_judge = ocr_judge or default_ocr_judge
        self.vlm_judge = vlm_judge or default_vlm_judge
        self.composition_judge = composition_judge or default_composition_judge

    @staticmethod
    def _zero_metrics() -> dict[str, float]:
        return {
            "ocr_hit_rate": 0.0,
            "keyword_hit_rate": 0.0,
            "random_text_rate": 1.0,
            "text_renderability_readability": 0.0,
            "scene_richness": 0.0,
            "text_position_reasonableness": 0.0,
            "keyword_carrier_match": 0.0,
            "ip_consistency": 0.0,
            "composition_quality": 0.0,
            "watermark_penalty": 1.0,
        }

    def score(self, sample: EvaluationSample, prediction: PromptOutput | None, candidate_id: str | None = None) -> dict[str, Any]:
        if prediction is None:
            return {"score": 0.0, "metrics": self._zero_metrics(), "artifact": None, "notes": []}
        try:
            artifact = self.image_generator.generate(sample=sample, prediction=prediction, candidate_id=candidate_id)
            ocr_metrics = self.ocr_judge.judge(artifact, sample)
            vlm_metrics = self.vlm_judge.judge(artifact, sample)
            composition_metrics = self.composition_judge.judge(artifact, sample)
            metrics = {**ocr_metrics, **vlm_metrics, **composition_metrics}
        except Exception as exc:
            return {
                "score": 0.0,
                "metrics": self._zero_metrics(),
                "artifact": None,
                "notes": [f"image_error:{type(exc).__name__}: {exc}"],
            }

        total = (
            metrics["scene_richness"] * self.config.image.scene_richness_weight
            + metrics["text_position_reasonableness"] * self.config.image.text_position_reasonableness_weight
            + metrics["text_renderability_readability"] * self.config.image.text_renderability_weight
            + metrics["keyword_carrier_match"] * self.config.image.keyword_carrier_match_weight
            + metrics["ip_consistency"] * self.config.image.ip_consistency_weight
            + metrics["composition_quality"] * self.config.image.composition_quality_weight
            + (1.0 - metrics["random_text_rate"]) * self.config.image.random_text_penalty_weight
        )
        return {
            "score": round(total, 4),
            "metrics": metrics,
            "artifact": artifact,
            "notes": [],
        }


class RewardPipeline:
    def __init__(
        self,
        config: RewardConfig,
        image_generator: ImageGenerator | None = None,
        ocr_judge: OCRJudge | None = None,
        vlm_judge: VLMJudge | None = None,
        composition_judge: CompositionJudge | None = None,
    ) -> None:
        self.text_scorer = TextRewardScorer(config)
        self.image_scorer = ImageRewardScorer(
            config,
            image_generator=image_generator,
            ocr_judge=ocr_judge,
            vlm_judge=vlm_judge,
            composition_judge=composition_judge,
        )

    def evaluate_sample(
        self,
        sample: EvaluationSample,
        prediction: PromptOutput | None,
        *,
        candidate_id: str = "default",
        adapter_path: str = "mock://adapter",
        error_message: str | None = None,
    ) -> RandOptRewardResult:
        text_report = self.text_scorer.score(sample, prediction, error_message=error_message)
        image_report = self.image_scorer.score(sample, prediction, candidate_id=candidate_id)
        total_reward = round((text_report["score"] + image_report["score"]) / 2.0, 4)
        combined_metrics = {**text_report["metrics"], **image_report["metrics"]}
        notes = list(text_report["notes"]) + list(image_report.get("notes", []))
        if error_message:
            notes.append(f"inference_error:{error_message}")
        return RandOptRewardResult(
            sample_id=sample.sample_id,
            candidate_id=candidate_id,
            adapter_path=adapter_path,
            text_reward=text_report["score"],
            image_reward=image_report["score"],
            total_reward=total_reward,
            metric_scores=combined_metrics,
            notes=notes,
            metadata={"artifact_ref": image_report["artifact"].image_ref if image_report["artifact"] else None},
        )
