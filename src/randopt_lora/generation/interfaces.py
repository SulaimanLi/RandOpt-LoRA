from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from randopt_lora.dataset.schemas import EvaluationSample, PromptOutput


def _stable_score(*parts: Any, minimum: float = 0.45, maximum: float = 0.95) -> float:
    joined = "||".join(str(part) for part in parts)
    digest = hashlib.md5(joined.encode("utf-8")).hexdigest()
    ratio = int(digest[:8], 16) / 0xFFFFFFFF
    return round(minimum + (maximum - minimum) * ratio, 4)


@dataclass
class GeneratedImageArtifact:
    sample_id: str
    image_ref: str
    prompt_output: PromptOutput
    metadata: dict[str, Any] = field(default_factory=dict)


class ImageGenerator(ABC):
    @abstractmethod
    def generate(
        self,
        sample: EvaluationSample,
        prediction: PromptOutput,
        candidate_id: str | None = None,
    ) -> GeneratedImageArtifact:
        raise NotImplementedError


class OCRJudge(ABC):
    @abstractmethod
    def judge(self, artifact: GeneratedImageArtifact, sample: EvaluationSample) -> dict[str, float]:
        raise NotImplementedError


class VLMJudge(ABC):
    @abstractmethod
    def judge(self, artifact: GeneratedImageArtifact, sample: EvaluationSample) -> dict[str, float]:
        raise NotImplementedError


class CompositionJudge(ABC):
    @abstractmethod
    def judge(self, artifact: GeneratedImageArtifact, sample: EvaluationSample) -> dict[str, float]:
        raise NotImplementedError


class MockImageGenerator(ImageGenerator):
    def generate(
        self,
        sample: EvaluationSample,
        prediction: PromptOutput,
        candidate_id: str | None = None,
    ) -> GeneratedImageArtifact:
        image_ref = f"mock://{sample.sample_id}/{candidate_id or 'default'}"
        scenario = sample.user_input.user_request.get("key_consumption_scenarios") or sample.user_input.summary
        commodities = sample.user_input.user_request.get("key_commodities") or sample.user_input.user_request.get("normalized_commodities") or []
        return GeneratedImageArtifact(
            sample_id=sample.sample_id,
            image_ref=image_ref,
            prompt_output=prediction,
            metadata={
                "candidate_id": candidate_id or "default",
                "scene": scenario,
                "commodities": commodities,
                "simulated_render_spec": {
                    "canvas": "1024x1024",
                    "primary_subjects": commodities[:3],
                    "requested_keyword_text": sample.user_input.keywords,
                    "scene_hint": scenario,
                },
            },
        )


class MockOCRJudge(OCRJudge):
    def judge(self, artifact: GeneratedImageArtifact, sample: EvaluationSample) -> dict[str, float]:
        prompt = artifact.prompt_output.prompt
        keywords = sample.user_input.keywords
        keyword_mentions = sum(1 for keyword in keywords if keyword in prompt)
        keyword_hit_rate = round(keyword_mentions / max(len(keywords), 1), 4)
        ocr_hit_rate = min(1.0, round(keyword_hit_rate + (0.2 if "清晰" in prompt or "可读" in prompt else 0.0), 4))
        random_text_rate = 0.35 if "随机文字" not in prompt and "乱码" not in artifact.prompt_output.negative_prompt else 0.08
        renderability = min(1.0, round(0.45 + (0.2 if "字体" in prompt else 0.0) + (0.15 if "可读" in prompt else 0.0), 4))
        return {
            "ocr_hit_rate": ocr_hit_rate,
            "keyword_hit_rate": keyword_hit_rate,
            "random_text_rate": random_text_rate,
            "text_renderability_readability": renderability,
        }


class MockVLMJudge(VLMJudge):
    def judge(self, artifact: GeneratedImageArtifact, sample: EvaluationSample) -> dict[str, float]:
        prompt = artifact.prompt_output.prompt
        annotation = sample.annotation
        scene_richness = 0.55
        for token in ("前景", "中景", "背景", "空间", "光线", "材质", "层次"):
            if token in prompt:
                scene_richness += 0.05
        scene_richness = round(min(scene_richness, 1.0), 4)

        text_position = 0.5
        if annotation and annotation.natural_text_carriers:
            text_position += 0.2
        if "位置" in prompt or "载体" in prompt:
            text_position += 0.15
        text_position = round(min(text_position, 1.0), 4)

        carrier_match = 0.4
        if annotation and annotation.natural_text_carriers:
            carrier = annotation.natural_text_carriers[0]
            if carrier.suggested_text in prompt:
                carrier_match += 0.3
            if carrier.carrier_type in prompt or carrier.font_style in prompt:
                carrier_match += 0.15
        carrier_match = round(min(carrier_match, 1.0), 4)

        ip_consistency = 0.92
        request_blob = str(sample.user_input.user_request)
        if "迪士尼" in prompt and "迪士尼" not in request_blob:
            ip_consistency = 0.2
        elif "原创" in prompt:
            ip_consistency = 0.96

        return {
            "scene_richness": scene_richness,
            "text_position_reasonableness": text_position,
            "keyword_carrier_match": carrier_match,
            "ip_consistency": ip_consistency,
        }


class MockCompositionJudge(CompositionJudge):
    def judge(self, artifact: GeneratedImageArtifact, sample: EvaluationSample) -> dict[str, float]:
        prompt = artifact.prompt_output.prompt
        composition = 0.55
        for token in ("构图", "留白", "空间关系", "视角", "稳定"):
            if token in prompt:
                composition += 0.07
        composition = round(min(composition, 1.0), 4)

        watermark_penalty = 0.35
        if "水印" in artifact.prompt_output.negative_prompt and "随机文字" in artifact.prompt_output.negative_prompt:
            watermark_penalty = 0.08
        noise = _stable_score(artifact.image_ref, prompt, minimum=-0.03, maximum=0.03)
        composition = round(max(0.0, min(1.0, composition + noise - 0.45)), 4)
        return {
            "composition_quality": composition,
            "watermark_penalty": watermark_penalty,
        }


def build_mock_generation_stack() -> tuple[ImageGenerator, OCRJudge, VLMJudge, CompositionJudge]:
    return MockImageGenerator(), MockOCRJudge(), MockVLMJudge(), MockCompositionJudge()
