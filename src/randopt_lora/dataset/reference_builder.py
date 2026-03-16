from __future__ import annotations

from randopt_lora.dataset.schemas import ABCStructuredAnnotation, PromptOutput, UserInputSample


class RuleBasedReferenceBuilder:
    """Fallback reference prompt builder when curated targets are unavailable."""

    def build(self, user_input: UserInputSample, annotation: ABCStructuredAnnotation) -> PromptOutput:
        summary = user_input.summary.rstrip("。.!? ")
        style_hint = (user_input.style_hint or "高质量中文商业生图").rstrip("。.!? ")
        scenario = str(user_input.user_request.get("key_consumption_scenarios", "")).strip()
        commodities = user_input.user_request.get("key_commodities") or user_input.user_request.get("normalized_commodities") or []
        keyword_instruction = ""
        if annotation.keyword_display_mode == "A_show" and user_input.keywords:
            carrier = annotation.natural_text_carriers[0] if annotation.natural_text_carriers else None
            if carrier:
                keyword_instruction = (
                    f" 通过{carrier.carrier_type}在{carrier.carrier_position}展示“{carrier.suggested_text}”，"
                    f"字体风格为{carrier.font_style}。"
                )
        clean_instruction = ""
        if annotation.clean_no_text_regions:
            region_names = "、".join(region.region_name for region in annotation.clean_no_text_regions[:2])
            clean_instruction = f" 保持{region_names}干净无随机文字。"
        commodity_instruction = ""
        if commodities:
            commodity_instruction = f" 明确呈现{'、'.join(commodities)}的主次层级、摆放关系与消费联想。"
        scenario_instruction = f" 场景设定在{scenario}。" if scenario else ""

        prompt = (
            f"{summary}。{scenario_instruction}风格参考：{style_hint}。"
            f"强调空间层次、主体与背景的前后关系、视角与光线。"
            f"{commodity_instruction}{keyword_instruction}{clean_instruction}"
            " 仅保留有意义的中文文字元素，避免水印与乱码。"
        )
        negative_prompt = "乱码，随机英文字，水印，错误文本位置，低清晰度，脏背景，结构混乱"
        return PromptOutput(prompt=prompt, negative_prompt=negative_prompt)
