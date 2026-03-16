from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from randopt_lora.utils.serialization import to_plain_data
from randopt_lora.utils.validation import (
    ValidationError,
    ensure,
    ensure_bool,
    ensure_choice,
    ensure_float,
    ensure_mapping,
    ensure_non_empty_string,
    ensure_optional_string,
    ensure_string_list,
)


KEYWORD_DISPLAY_MODES = ("A_show", "B_ignore")
DIFFICULTY_BUCKETS = ("easy", "medium", "hard")
DATA_SPLITS = ("train", "val", "test")
MESSAGE_ROLES = ("system", "user", "assistant")


@dataclass
class UserInputSample:
    sample_id: str
    user_request: dict[str, Any]
    summary: str
    keywords: list[str] = field(default_factory=list)
    style_hint: str | None = None
    language: str = "zh-CN"
    source: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.sample_id = ensure_non_empty_string("sample_id", self.sample_id)
        self.user_request = ensure_mapping("user_request", self.user_request, allow_empty=False)
        self.summary = ensure_non_empty_string("summary", self.summary)
        self.keywords = ensure_string_list("keywords", self.keywords)
        self.style_hint = ensure_optional_string("style_hint", self.style_hint)
        self.language = ensure_non_empty_string("language", self.language)
        self.source = ensure_non_empty_string("source", self.source)
        self.metadata = ensure_mapping("metadata", self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return to_plain_data(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "UserInputSample":
        return cls(
            sample_id=payload["sample_id"],
            user_request=payload["user_request"],
            summary=payload["summary"],
            keywords=payload.get("keywords", []),
            style_hint=payload.get("style_hint"),
            language=payload.get("language", "zh-CN"),
            source=payload.get("source", "unknown"),
            metadata=payload.get("metadata", {}),
        )


@dataclass
class PromptOutput:
    prompt: str
    negative_prompt: str = ""

    def __post_init__(self) -> None:
        self.prompt = ensure_non_empty_string("prompt", self.prompt)
        self.negative_prompt = ensure_non_empty_string("negative_prompt", self.negative_prompt, allow_blank=True)

    def to_dict(self) -> dict[str, str]:
        return {"prompt": self.prompt, "negative_prompt": self.negative_prompt}

    def to_json_string(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PromptOutput":
        extra_keys = set(payload) - {"prompt", "negative_prompt"}
        ensure(not extra_keys, f"PromptOutput only allows prompt/negative_prompt, got {sorted(extra_keys)}")
        return cls(
            prompt=payload["prompt"],
            negative_prompt=payload.get("negative_prompt", ""),
        )


@dataclass
class NaturalTextCarrier:
    carrier_type: str
    carrier_position: str
    suggested_text: str
    font_style: str
    reason: str

    def __post_init__(self) -> None:
        self.carrier_type = ensure_non_empty_string("carrier_type", self.carrier_type)
        self.carrier_position = ensure_non_empty_string("carrier_position", self.carrier_position)
        self.suggested_text = ensure_non_empty_string("suggested_text", self.suggested_text)
        self.font_style = ensure_non_empty_string("font_style", self.font_style)
        self.reason = ensure_non_empty_string("reason", self.reason)

    def to_dict(self) -> dict[str, str]:
        return to_plain_data(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "NaturalTextCarrier":
        return cls(
            carrier_type=payload["carrier_type"],
            carrier_position=payload["carrier_position"],
            suggested_text=payload["suggested_text"],
            font_style=payload["font_style"],
            reason=payload["reason"],
        )


@dataclass
class CleanNoTextRegion:
    region_name: str
    reason: str

    def __post_init__(self) -> None:
        self.region_name = ensure_non_empty_string("region_name", self.region_name)
        self.reason = ensure_non_empty_string("reason", self.reason)

    def to_dict(self) -> dict[str, str]:
        return to_plain_data(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CleanNoTextRegion":
        return cls(region_name=payload["region_name"], reason=payload["reason"])


@dataclass
class ABCStructuredAnnotation:
    keyword_display_mode: str
    keyword_display_reason: str
    natural_text_carriers: list[NaturalTextCarrier] = field(default_factory=list)
    clean_no_text_regions: list[CleanNoTextRegion] = field(default_factory=list)
    difficulty_bucket: str = "medium"
    quality_flags: list[str] = field(default_factory=list)
    source: str = "rule"
    low_confidence: bool = False

    def __post_init__(self) -> None:
        self.keyword_display_mode = ensure_choice("keyword_display_mode", self.keyword_display_mode, KEYWORD_DISPLAY_MODES)
        self.keyword_display_reason = ensure_non_empty_string("keyword_display_reason", self.keyword_display_reason)
        self.natural_text_carriers = [
            item if isinstance(item, NaturalTextCarrier) else NaturalTextCarrier.from_dict(item)
            for item in self.natural_text_carriers
        ]
        self.clean_no_text_regions = [
            item if isinstance(item, CleanNoTextRegion) else CleanNoTextRegion.from_dict(item)
            for item in self.clean_no_text_regions
        ]
        self.difficulty_bucket = ensure_choice("difficulty_bucket", self.difficulty_bucket, DIFFICULTY_BUCKETS)
        self.quality_flags = ensure_string_list("quality_flags", self.quality_flags)
        self.source = ensure_non_empty_string("source", self.source)
        self.low_confidence = ensure_bool("low_confidence", self.low_confidence)

    def to_dict(self) -> dict[str, Any]:
        return to_plain_data(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ABCStructuredAnnotation":
        return cls(
            keyword_display_mode=payload["keyword_display_mode"],
            keyword_display_reason=payload["keyword_display_reason"],
            natural_text_carriers=payload.get("natural_text_carriers", []),
            clean_no_text_regions=payload.get("clean_no_text_regions", []),
            difficulty_bucket=payload.get("difficulty_bucket", "medium"),
            quality_flags=payload.get("quality_flags", []),
            source=payload.get("source", "rule"),
            low_confidence=payload.get("low_confidence", False),
        )


@dataclass
class ChatMessage:
    role: str
    content: str

    def __post_init__(self) -> None:
        self.role = ensure_choice("role", self.role, MESSAGE_ROLES)
        self.content = ensure_non_empty_string("content", self.content)

    def to_dict(self) -> dict[str, str]:
        return to_plain_data(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ChatMessage":
        return cls(role=payload["role"], content=payload["content"])


@dataclass
class TrainingSample:
    sample_id: str
    user_input: UserInputSample
    target_output: PromptOutput
    annotation: ABCStructuredAnnotation
    split: str
    messages: list[ChatMessage]
    system_prompt_path: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.sample_id = ensure_non_empty_string("sample_id", self.sample_id)
        self.user_input = self.user_input if isinstance(self.user_input, UserInputSample) else UserInputSample.from_dict(self.user_input)
        self.target_output = self.target_output if isinstance(self.target_output, PromptOutput) else PromptOutput.from_dict(self.target_output)
        self.annotation = self.annotation if isinstance(self.annotation, ABCStructuredAnnotation) else ABCStructuredAnnotation.from_dict(self.annotation)
        self.split = ensure_choice("split", self.split, DATA_SPLITS)
        self.messages = [item if isinstance(item, ChatMessage) else ChatMessage.from_dict(item) for item in self.messages]
        ensure(len(self.messages) >= 3, "messages must include at least system, user, assistant")
        self.system_prompt_path = ensure_non_empty_string("system_prompt_path", self.system_prompt_path)
        self.metadata = ensure_mapping("metadata", self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return to_plain_data(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TrainingSample":
        return cls(
            sample_id=payload["sample_id"],
            user_input=payload["user_input"],
            target_output=payload["target_output"],
            annotation=payload["annotation"],
            split=payload["split"],
            messages=payload["messages"],
            system_prompt_path=payload["system_prompt_path"],
            metadata=payload.get("metadata", {}),
        )


@dataclass
class EvaluationSample:
    sample_id: str
    user_input: UserInputSample
    reference_output: PromptOutput | None = None
    annotation: ABCStructuredAnnotation | None = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.sample_id = ensure_non_empty_string("sample_id", self.sample_id)
        self.user_input = self.user_input if isinstance(self.user_input, UserInputSample) else UserInputSample.from_dict(self.user_input)
        if self.reference_output is not None and not isinstance(self.reference_output, PromptOutput):
            self.reference_output = PromptOutput.from_dict(self.reference_output)
        if self.annotation is not None and not isinstance(self.annotation, ABCStructuredAnnotation):
            self.annotation = ABCStructuredAnnotation.from_dict(self.annotation)
        self.tags = ensure_string_list("tags", self.tags)
        self.metadata = ensure_mapping("metadata", self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return to_plain_data(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EvaluationSample":
        return cls(
            sample_id=payload["sample_id"],
            user_input=payload["user_input"],
            reference_output=payload.get("reference_output"),
            annotation=payload.get("annotation"),
            tags=payload.get("tags", []),
            metadata=payload.get("metadata", {}),
        )


@dataclass
class RandOptRewardResult:
    sample_id: str
    candidate_id: str
    adapter_path: str
    text_reward: float
    image_reward: float
    total_reward: float
    metric_scores: dict[str, float]
    notes: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.sample_id = ensure_non_empty_string("sample_id", self.sample_id)
        self.candidate_id = ensure_non_empty_string("candidate_id", self.candidate_id)
        self.adapter_path = ensure_non_empty_string("adapter_path", self.adapter_path)
        self.text_reward = ensure_float("text_reward", self.text_reward)
        self.image_reward = ensure_float("image_reward", self.image_reward)
        self.total_reward = ensure_float("total_reward", self.total_reward)
        self.metric_scores = ensure_mapping("metric_scores", self.metric_scores)
        for metric_name, metric_value in self.metric_scores.items():
            ensure_non_empty_string("metric_scores key", metric_name)
            ensure_float(f"metric_scores[{metric_name}]", metric_value)
        self.notes = ensure_string_list("notes", self.notes)
        self.metadata = ensure_mapping("metadata", self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return to_plain_data(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RandOptRewardResult":
        return cls(
            sample_id=payload["sample_id"],
            candidate_id=payload["candidate_id"],
            adapter_path=payload["adapter_path"],
            text_reward=payload["text_reward"],
            image_reward=payload["image_reward"],
            total_reward=payload["total_reward"],
            metric_scores=payload.get("metric_scores", {}),
            notes=payload.get("notes", []),
            metadata=payload.get("metadata", {}),
        )


def assert_prompt_output_json(payload: dict[str, Any]) -> PromptOutput:
    try:
        return PromptOutput.from_dict(payload)
    except KeyError as exc:
        raise ValidationError(f"Missing required prompt output key: {exc}") from exc
