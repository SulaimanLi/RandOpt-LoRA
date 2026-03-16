from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from randopt_lora.annotation.auto_annotator import AutoAnnotator
from randopt_lora.dataset.reference_builder import RuleBasedReferenceBuilder
from randopt_lora.dataset.schemas import EvaluationSample, PromptOutput, UserInputSample, assert_prompt_output_json
from randopt_lora.utils.logging import get_logger
from randopt_lora.utils.paths import resolve_path

LOGGER = get_logger(__name__)


class BasePredictor(ABC):
    @abstractmethod
    def predict(
        self,
        user_input: UserInputSample,
        system_prompt_text: str,
        model_variant: str = "baseline",
    ) -> PromptOutput:
        raise NotImplementedError


class MockPredictor(BasePredictor):
    def __init__(self, adapter_path: str | None = None) -> None:
        self.adapter_path = adapter_path
        self.annotator = AutoAnnotator()
        self.reference_builder = RuleBasedReferenceBuilder()
        self.adapter_metadata = self._load_adapter_metadata(adapter_path)

    def _load_adapter_metadata(self, adapter_path: str | None) -> dict[str, Any]:
        if not adapter_path:
            return {}
        resolved = resolve_path(adapter_path)
        if resolved.exists():
            try:
                return json.loads(resolved.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                LOGGER.warning("Adapter metadata at %s is not valid JSON; ignoring.", resolved)
        return {}

    def predict(
        self,
        user_input: UserInputSample,
        system_prompt_text: str,
        model_variant: str = "baseline",
    ) -> PromptOutput:
        annotation = self.annotator.annotate(user_input=user_input, system_prompt_text=system_prompt_text)
        output = self.reference_builder.build(user_input, annotation)
        clean_summary = user_input.summary.rstrip("。.!? ")
        clean_style = (user_input.style_hint or "高质量中文生图").rstrip("。.!? ")

        variant = model_variant.lower()
        if variant == "baseline":
            prompt = f"{clean_summary}。{clean_style}。主体突出，避免杂乱。"
        elif variant == "sft":
            prompt = output.prompt + " 严格保持 JSON 输出稳定，仅在自然载体上放置必要文字。"
        else:
            reward_bias = self.adapter_metadata.get("reward_focus", "文字位置与可渲染性")
            extra_clauses: list[str] = []
            if self.adapter_metadata.get("text_position_bonus", 0.0) >= 0.12:
                extra_clauses.append("文字位置精确并服从载体边界")
            if self.adapter_metadata.get("text_render_bonus", 0.0) >= 0.12:
                extra_clauses.append("中文文字清晰可读且便于渲染")
            if self.adapter_metadata.get("scene_bonus", 0.0) >= 0.1:
                extra_clauses.append("空间层次丰富且构图留白稳定")
            suffix = "，".join(extra_clauses)
            prompt = output.prompt + f" 重点优化{reward_bias}，强化文字摆放合理性与空间叙事。{suffix}"

        negative_prompt = output.negative_prompt
        return PromptOutput(prompt=prompt, negative_prompt=negative_prompt)


class TransformersPredictor(BasePredictor):
    def __init__(self, base_model_name: str, adapter_path: str | None = None, max_new_tokens: int = 512) -> None:
        try:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("transformers/peft are required for TransformersPredictor") from exc

        self._auto_model_cls = AutoModelForCausalLM
        self._auto_tokenizer_cls = AutoTokenizer
        self._peft_model_cls = PeftModel
        self.base_model_name = base_model_name
        self.adapter_path = adapter_path
        self.max_new_tokens = max_new_tokens
        self.tokenizer = self._auto_tokenizer_cls.from_pretrained(base_model_name, trust_remote_code=True)
        self.model = self._auto_model_cls.from_pretrained(base_model_name, trust_remote_code=True)
        if adapter_path and resolve_path(adapter_path).exists():
            self.model = self._peft_model_cls.from_pretrained(self.model, str(resolve_path(adapter_path)))

    def predict(
        self,
        user_input: UserInputSample,
        system_prompt_text: str,
        model_variant: str = "baseline",
    ) -> PromptOutput:
        messages = [
            {"role": "system", "content": system_prompt_text},
            {"role": "user", "content": json.dumps(user_input.to_dict(), ensure_ascii=False)},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = self.tokenizer(prompt_text, return_tensors="pt")
        if hasattr(self.model, "device"):
            encoded = {name: tensor.to(self.model.device) for name, tensor in encoded.items()}
        outputs = self.model.generate(**encoded, max_new_tokens=self.max_new_tokens)
        input_length = int(encoded["input_ids"].shape[-1])
        generated_tokens = outputs[0][input_length:]
        decoded = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        payload = self._extract_json(decoded)
        return assert_prompt_output_json(payload)

    def _extract_json(self, decoded_text: str) -> dict[str, Any]:
        start_positions = [index for index, char in enumerate(decoded_text) if char == "{"]
        if not start_positions:
            raise ValueError(f"Model output did not contain JSON: {decoded_text}")

        for start in start_positions:
            depth = 0
            for end in range(start, len(decoded_text)):
                char = decoded_text[end]
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = decoded_text[start : end + 1]
                        try:
                            payload = json.loads(candidate)
                            PromptOutput.from_dict(payload)
                            return payload
                        except (json.JSONDecodeError, KeyError, ValueError):
                            break
        raise ValueError(f"Model output did not contain a valid prompt JSON object: {decoded_text}")


def build_predictor(
    predictor_type: str,
    *,
    base_model_name: str,
    adapter_path: str | None,
    max_new_tokens: int,
) -> BasePredictor:
    if predictor_type == "transformers":
        return TransformersPredictor(
            base_model_name=base_model_name,
            adapter_path=adapter_path,
            max_new_tokens=max_new_tokens,
        )
    return MockPredictor(adapter_path=adapter_path)
