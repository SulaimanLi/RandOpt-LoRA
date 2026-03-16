from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from randopt_lora.dataset.schemas import (
    ABCStructuredAnnotation,
    CleanNoTextRegion,
    EvaluationSample,
    NaturalTextCarrier,
    PromptOutput,
    UserInputSample,
)
from randopt_lora.utils.jsonl import write_jsonl
from randopt_lora.utils.logging import get_logger
from randopt_lora.utils.paths import ensure_dir

LOGGER = get_logger(__name__)


SCENARIOS = [
    {
        "scene_type": "饮品海报",
        "summary": "为春季限定抹茶拿铁设计一张商场海报，重点突出清新感和上新氛围。",
        "keywords": ["春季上新", "抹茶拿铁", "限定特调"],
        "style_hint": "日系通透商业摄影",
        "text_signal": True,
        "carriers": ["海报主标题", "价格吊牌"],
        "clean_regions": ["杯身高光区域", "背景虚化区域"],
    },
    {
        "scene_type": "电商商品主图",
        "summary": "生成一张高端护肤精华主图，强调瓶身材质、金色光泽和极简背景。",
        "keywords": ["修护", "焕亮"],
        "style_hint": "高端电商棚拍",
        "text_signal": False,
        "carriers": [],
        "clean_regions": ["产品瓶身主体", "大面积背景留白"],
    },
    {
        "scene_type": "活动横幅",
        "summary": "制作儿童节活动横幅，画面活泼，需要合理承载主标题和副标题。",
        "keywords": ["六一快乐", "亲子市集"],
        "style_hint": "明亮插画风",
        "text_signal": True,
        "carriers": ["横幅标题区", "路牌式导视牌"],
        "clean_regions": ["人物面部区域", "天空留白区域"],
    },
    {
        "scene_type": "旅行场景图",
        "summary": "生成一张青海湖旅行宣传图，重点是辽阔空间关系和自然光。",
        "keywords": ["青海湖", "自由远行"],
        "style_hint": "电影感风光摄影",
        "text_signal": False,
        "carriers": [],
        "clean_regions": ["湖面反光区域", "远山天空交界处"],
    },
]


@dataclass
class MockDataBundle:
    samples: list[EvaluationSample]
    path: str


class MockDataGenerator:
    def __init__(self, seed: int = 42) -> None:
        self.random = random.Random(seed)

    def _build_annotation(self, scenario: dict[str, Any], sample_id: str) -> ABCStructuredAnnotation:
        show_text = bool(scenario["text_signal"])
        carriers = [
            NaturalTextCarrier(
                carrier_type="graphic_panel" if "标题" in carrier else "signage",
                carrier_position="upper_center" if "标题" in carrier else "lower_right",
                suggested_text=scenario["keywords"][0],
                font_style="粗体无衬线" if show_text else "极简无字",
                reason=f"{carrier}可以自然承载关键词，避免随机文字散落。",
            )
            for carrier in scenario["carriers"]
        ]
        clean_regions = [
            CleanNoTextRegion(region_name=region, reason="该区域若出现文字会破坏主体观感或造成乱码。")
            for region in scenario["clean_regions"]
        ]
        difficulty = self.random.choice(["easy", "medium", "hard"])
        return ABCStructuredAnnotation(
            keyword_display_mode="A_show" if show_text else "B_ignore",
            keyword_display_reason="该场景具有天然文案承载位。" if show_text else "该场景应优先保证画面纯净，不建议展示关键词文字。",
            natural_text_carriers=carriers,
            clean_no_text_regions=clean_regions,
            difficulty_bucket=difficulty,
            quality_flags=["mock_data", scenario["scene_type"]],
            source=f"mock::{sample_id}",
            low_confidence=not show_text and difficulty == "hard",
        )

    def _build_reference_output(self, scenario: dict[str, Any], annotation: ABCStructuredAnnotation) -> PromptOutput:
        keyword_clause = ""
        if annotation.keyword_display_mode == "A_show" and scenario["keywords"]:
            keyword_clause = f" 画面中的文字仅通过自然载体展示“{scenario['keywords'][0]}”，位置克制且清晰可读。"

        prompt = (
            f"{scenario['scene_type']}，{scenario['summary']}，{scenario['style_hint']}。"
            f"强调前景主体、中景辅助元素和背景层次，明确镜头视角、光线方向、材质细节与留白规划。"
            f"{keyword_clause} 保持空间关系明确、构图稳定、中文审美自然。"
        )
        negative_prompt = "低清晰度，杂乱构图，随机乱码，错误文字位置，水印，畸形透视，脏背景"
        return PromptOutput(prompt=prompt, negative_prompt=negative_prompt)

    def build_samples(self, count: int = 12) -> list[EvaluationSample]:
        samples: list[EvaluationSample] = []
        for index in range(count):
            scenario = SCENARIOS[index % len(SCENARIOS)]
            sample_id = f"mock-{index:03d}"
            user_input = UserInputSample(
                sample_id=sample_id,
                user_request={
                    "scene_type": scenario["scene_type"],
                    "summary": scenario["summary"],
                    "keywords": scenario["keywords"],
                    "style_hint": scenario["style_hint"],
                    "text_signal": scenario["text_signal"],
                },
                summary=scenario["summary"],
                keywords=list(scenario["keywords"]),
                style_hint=scenario["style_hint"],
                source="mock",
                metadata={"scenario_index": index % len(SCENARIOS)},
            )
            annotation = self._build_annotation(scenario, sample_id)
            reference_output = self._build_reference_output(scenario, annotation)
            samples.append(
                EvaluationSample(
                    sample_id=sample_id,
                    user_input=user_input,
                    reference_output=reference_output,
                    annotation=annotation,
                    tags=["mock", scenario["scene_type"]],
                    metadata={"scene_type": scenario["scene_type"]},
                )
            )
        return samples

    def export(self, output_path: str = "data/mock/mock_eval_samples.jsonl", count: int = 12) -> MockDataBundle:
        ensure_dir(Path(output_path).parent)
        samples = self.build_samples(count=count)
        write_jsonl(output_path, [sample.to_dict() for sample in samples])
        LOGGER.info("Wrote %s mock samples to %s", len(samples), output_path)
        return MockDataBundle(samples=samples, path=output_path)
