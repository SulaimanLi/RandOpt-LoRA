from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

from randopt_lora.dataset.schemas import (
    ABCStructuredAnnotation,
    CleanNoTextRegion,
    EvaluationSample,
    NaturalTextCarrier,
    PromptOutput,
    UserInputSample,
)
from randopt_lora.utils.logging import get_logger

LOGGER = get_logger(__name__)

TEXT_CUE_WORDS = ("海报", "横幅", "banner", "标题", "logo", "标语", "招牌", "包装", "封面", "路牌")
LANDSCAPE_CUES = ("旅行", "风光", "湖", "山", "天空", "自然", "辽阔")
PORTRAIT_CUES = ("人物", "儿童", "人像", "模特", "肖像")
PRODUCT_CUES = ("商品", "精华", "饮品", "护肤", "包装", "瓶身")
MARKETING_KEYWORD_CUES = ("入", "党", "风", "续命", "省钱", "闭眼", "狂热", "休闲", "推荐", "必买", "小能手")


class BaseAnnotator(ABC):
    @abstractmethod
    def annotate(
        self,
        user_input: UserInputSample,
        reference_output: PromptOutput | None = None,
        system_prompt_text: str = "",
    ) -> ABCStructuredAnnotation:
        raise NotImplementedError

    def batch_annotate(
        self,
        samples: Iterable[EvaluationSample],
        system_prompt_text: str = "",
    ) -> list[ABCStructuredAnnotation]:
        annotations: list[ABCStructuredAnnotation] = []
        for sample in samples:
            annotations.append(
                self.annotate(
                    user_input=sample.user_input,
                    reference_output=sample.reference_output,
                    system_prompt_text=system_prompt_text,
                )
            )
        return annotations


class RuleBasedAutoAnnotator(BaseAnnotator):
    def _has_text_signal(self, user_input: UserInputSample, reference_output: PromptOutput | None) -> bool:
        summary = user_input.summary.lower()
        request_blob = " ".join(str(value).lower() for value in user_input.user_request.values())
        raw_keywords = "".join(user_input.keywords)
        if any(cue in summary or cue in request_blob for cue in TEXT_CUE_WORDS):
            return True
        if ("key_consumption_scenarios" in user_input.user_request or "key_commodities" in user_input.user_request) and (
            any(cue in raw_keywords for cue in MARKETING_KEYWORD_CUES) or len(user_input.keywords) > 0
        ):
            return True
        if isinstance(user_input.user_request.get("text_signal"), bool):
            return bool(user_input.user_request["text_signal"])
        if reference_output and any(token in reference_output.prompt for token in ("文字", "标题", "文案", "可读")):
            return True
        return False

    def _infer_carriers(self, user_input: UserInputSample) -> list[NaturalTextCarrier]:
        summary = user_input.summary
        scenario = str(user_input.user_request.get("key_consumption_scenarios", ""))
        main_text = user_input.keywords[0] if user_input.keywords else "品牌主标题"
        carriers: list[NaturalTextCarrier] = []

        if any(token in scenario for token in ("路边", "摊位", "夜市")):
            carriers.append(
                NaturalTextCarrier(
                    carrier_type="menu_board",
                    carrier_position="upper_left",
                    suggested_text=main_text,
                    font_style="手写招牌体",
                    reason="路边摊与夜市场景天然适合在菜单牌或摊位招牌上放置醒目文案。",
                )
            )
        if "商场" in scenario:
            carriers.append(
                NaturalTextCarrier(
                    carrier_type="lightbox_poster",
                    carrier_position="center_back",
                    suggested_text=main_text,
                    font_style="品牌促销黑体",
                    reason="商场环境常见灯箱海报，可自然承载营销型关键词。",
                )
            )
        if any(token in scenario for token in ("大学", "校园")):
            carriers.append(
                NaturalTextCarrier(
                    carrier_type="notice_board",
                    carrier_position="upper_center",
                    suggested_text=main_text,
                    font_style="年轻感圆角黑体",
                    reason="校园场景适合公告栏、宣传板或社团海报形式的文字展示。",
                )
            )
        if any(token in scenario for token in ("家里", "沙发")):
            carriers.append(
                NaturalTextCarrier(
                    carrier_type="phone_screen_card",
                    carrier_position="foreground_right",
                    suggested_text=main_text,
                    font_style="社交媒体标题体",
                    reason="居家沙发场景可借助手机屏或购物卡片承载文字，避免文字悬浮。",
                )
            )
        if "海报" in summary or "横幅" in summary:
            carriers.append(
                NaturalTextCarrier(
                    carrier_type="graphic_panel",
                    carrier_position="upper_center",
                    suggested_text=main_text,
                    font_style="醒目无衬线",
                    reason="海报或横幅天然存在主标题区，适合稳定承载关键词。",
                )
            )
        if "包装" in summary or "瓶身" in summary or "商品" in summary:
            carriers.append(
                NaturalTextCarrier(
                    carrier_type="product_label",
                    carrier_position="center_front",
                    suggested_text=main_text,
                    font_style="品牌化细黑体",
                    reason="产品正面标签是更自然的文字容器，便于保持商业真实感。",
                )
            )
        if "活动" in summary or "导视" in summary or "路牌" in summary:
            carriers.append(
                NaturalTextCarrier(
                    carrier_type="signage",
                    carrier_position="lower_right",
                    suggested_text=main_text,
                    font_style="圆角醒目标识体",
                    reason="活动场景常见导视牌，可减少文字漂浮感。",
                )
            )
        if not carriers:
            carriers.append(
                NaturalTextCarrier(
                    carrier_type="caption_panel",
                    carrier_position="upper_left",
                    suggested_text=main_text,
                    font_style="简洁无衬线",
                    reason="缺少更强场景线索时，使用克制的说明面板作为保守默认值。",
                )
            )
        return carriers

    def _infer_clean_regions(self, user_input: UserInputSample) -> list[CleanNoTextRegion]:
        summary = user_input.summary
        commodities = user_input.user_request.get("key_commodities") or user_input.user_request.get("normalized_commodities") or []
        regions: list[CleanNoTextRegion] = []
        if any(cue in summary for cue in PORTRAIT_CUES):
            regions.append(CleanNoTextRegion(region_name="人物面部区域", reason="避免在面部附近出现乱码或遮挡主体。"))
        if any(cue in summary for cue in LANDSCAPE_CUES):
            regions.append(CleanNoTextRegion(region_name="远景天空区域", reason="天空区域出现文字易产生脏点或破坏空间纵深。"))
            regions.append(CleanNoTextRegion(region_name="主体倒影区域", reason="反光区域不宜出现随机文字。"))
        if any(cue in summary for cue in PRODUCT_CUES):
            regions.append(CleanNoTextRegion(region_name="产品主体高光区域", reason="高光区需要保持纯净以体现材质。"))
        if commodities:
            regions.append(CleanNoTextRegion(region_name="核心商品主体区域", reason="商品主体附近应避免无意义文字遮挡品类识别。"))
        if not regions:
            regions.append(CleanNoTextRegion(region_name="主体核心视觉区", reason="核心主体附近不应混入无意义文字。"))
            regions.append(CleanNoTextRegion(region_name="大面积留白背景", reason="留白区域需保持干净，避免模板化文字污染。"))
        return regions

    def annotate(
        self,
        user_input: UserInputSample,
        reference_output: PromptOutput | None = None,
        system_prompt_text: str = "",
    ) -> ABCStructuredAnnotation:
        has_keywords = bool(user_input.keywords)
        has_text_signal = self._has_text_signal(user_input, reference_output)
        show_keywords = has_keywords and has_text_signal

        carriers = self._infer_carriers(user_input) if show_keywords else []
        clean_regions = self._infer_clean_regions(user_input)

        bucket_score = len(user_input.keywords) + len(clean_regions) + len(carriers)
        difficulty = "hard" if bucket_score >= 6 else "medium" if bucket_score >= 4 else "easy"
        low_confidence = not has_keywords or (not has_text_signal and len(user_input.summary) < 16)
        if system_prompt_text and "strict" in system_prompt_text.lower():
            low_confidence = False

        reason = (
            "存在可自然承载关键词的版面或物理载体，建议展示关键词文字。"
            if show_keywords
            else "该任务更适合保持画面纯净，关键词作为语义约束而非视觉文字元素。"
        )

        quality_flags = ["auto_annotated", "keywords_present" if has_keywords else "no_keywords"]
        if reference_output is not None:
            quality_flags.append("reference_guided")
        if has_text_signal:
            quality_flags.append("text_signal_detected")

        annotation = ABCStructuredAnnotation(
            keyword_display_mode="A_show" if show_keywords else "B_ignore",
            keyword_display_reason=reason,
            natural_text_carriers=carriers,
            clean_no_text_regions=clean_regions,
            difficulty_bucket=difficulty,
            quality_flags=quality_flags,
            source="rule_based_auto_annotator",
            low_confidence=low_confidence,
        )
        LOGGER.debug("Annotated %s with mode=%s", user_input.sample_id, annotation.keyword_display_mode)
        return annotation


AutoAnnotator = RuleBasedAutoAnnotator
