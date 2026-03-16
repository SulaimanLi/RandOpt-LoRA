from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from randopt_lora.utils.paths import resolve_path
from randopt_lora.utils.serialization import to_plain_data
from randopt_lora.utils.validation import (
    ensure,
    ensure_bool,
    ensure_choice,
    ensure_float,
    ensure_int,
    ensure_mapping,
    ensure_non_empty_string,
    ensure_optional_string,
    ensure_ratio_triplet,
    ensure_string_list,
)

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    yaml = None


@dataclass
class PathConfig:
    raw_dir: str = "data/raw"
    intermediate_dir: str = "data/intermediate"
    processed_dir: str = "data/processed"
    mock_dir: str = "data/mock"
    output_dir: str = "outputs"
    system_prompt_path: str = "/mnt/nas/xiancheng_522760/AIGC/projects/generative-pic/prompt/system_prompt_text.md"

    def __post_init__(self) -> None:
        self.raw_dir = ensure_non_empty_string("raw_dir", self.raw_dir)
        self.intermediate_dir = ensure_non_empty_string("intermediate_dir", self.intermediate_dir)
        self.processed_dir = ensure_non_empty_string("processed_dir", self.processed_dir)
        self.mock_dir = ensure_non_empty_string("mock_dir", self.mock_dir)
        self.output_dir = ensure_non_empty_string("output_dir", self.output_dir)
        self.system_prompt_path = ensure_non_empty_string("system_prompt_path", self.system_prompt_path)


@dataclass
class SplitConfig:
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    bucket_by: str = "difficulty_bucket"

    def __post_init__(self) -> None:
        self.train_ratio = ensure_float("train_ratio", self.train_ratio, minimum=0.0, maximum=1.0)
        self.val_ratio = ensure_float("val_ratio", self.val_ratio, minimum=0.0, maximum=1.0)
        self.test_ratio = ensure_float("test_ratio", self.test_ratio, minimum=0.0, maximum=1.0)
        ensure_ratio_triplet(self.train_ratio, self.val_ratio, self.test_ratio)
        self.random_seed = ensure_int("random_seed", self.random_seed, minimum=0)
        self.bucket_by = ensure_non_empty_string("bucket_by", self.bucket_by)


@dataclass
class DataConfig:
    source_mode: str = "mock"
    source_jsonl: str | None = None
    sample_limit: int = 12
    generate_mock_if_missing: bool = True
    split: SplitConfig = field(default_factory=SplitConfig)

    def __post_init__(self) -> None:
        self.source_mode = ensure_choice("source_mode", self.source_mode, ("mock", "raw", "processed"))
        self.source_jsonl = ensure_optional_string("source_jsonl", self.source_jsonl)
        self.sample_limit = ensure_int("sample_limit", self.sample_limit, minimum=1)
        self.generate_mock_if_missing = ensure_bool("generate_mock_if_missing", self.generate_mock_if_missing)
        if not isinstance(self.split, SplitConfig):
            self.split = SplitConfig(**self.split)


@dataclass
class SFTConfig:
    dry_run: bool = True
    base_model_name: str = "Qwen/Qwen3.5-9B"
    tiny_fallback_model: str = "mock-qwen-tiny"
    output_dir: str = "outputs/sft"
    max_seq_length: int = 2048
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])

    def __post_init__(self) -> None:
        self.dry_run = ensure_bool("dry_run", self.dry_run)
        self.base_model_name = ensure_non_empty_string("base_model_name", self.base_model_name)
        self.tiny_fallback_model = ensure_non_empty_string("tiny_fallback_model", self.tiny_fallback_model)
        self.output_dir = ensure_non_empty_string("output_dir", self.output_dir)
        self.max_seq_length = ensure_int("max_seq_length", self.max_seq_length, minimum=128)
        self.num_train_epochs = ensure_int("num_train_epochs", self.num_train_epochs, minimum=1)
        self.per_device_train_batch_size = ensure_int("per_device_train_batch_size", self.per_device_train_batch_size, minimum=1)
        self.gradient_accumulation_steps = ensure_int("gradient_accumulation_steps", self.gradient_accumulation_steps, minimum=1)
        self.learning_rate = ensure_float("learning_rate", self.learning_rate, minimum=1e-8)
        self.lora_r = ensure_int("lora_r", self.lora_r, minimum=1)
        self.lora_alpha = ensure_int("lora_alpha", self.lora_alpha, minimum=1)
        self.lora_dropout = ensure_float("lora_dropout", self.lora_dropout, minimum=0.0, maximum=1.0)
        self.lora_target_modules = ensure_string_list("lora_target_modules", self.lora_target_modules, allow_empty=False)


@dataclass
class TextRewardConfig:
    valid_json_weight: float = 0.15
    strict_keys_weight: float = 0.1
    prompt_length_weight: float = 0.1
    abc_coverage_weight: float = 0.2
    constraint_violation_weight: float = 0.2
    redundancy_penalty_weight: float = 0.25

    def __post_init__(self) -> None:
        for field_name in (
            "valid_json_weight",
            "strict_keys_weight",
            "prompt_length_weight",
            "abc_coverage_weight",
            "constraint_violation_weight",
            "redundancy_penalty_weight",
        ):
            setattr(self, field_name, ensure_float(field_name, getattr(self, field_name), minimum=0.0))


@dataclass
class ImageRewardConfig:
    scene_richness_weight: float = 0.12
    text_position_reasonableness_weight: float = 0.22
    text_renderability_weight: float = 0.22
    keyword_carrier_match_weight: float = 0.14
    ip_consistency_weight: float = 0.1
    composition_quality_weight: float = 0.12
    random_text_penalty_weight: float = 0.08

    def __post_init__(self) -> None:
        for field_name in (
            "scene_richness_weight",
            "text_position_reasonableness_weight",
            "text_renderability_weight",
            "keyword_carrier_match_weight",
            "ip_consistency_weight",
            "composition_quality_weight",
            "random_text_penalty_weight",
        ):
            setattr(self, field_name, ensure_float(field_name, getattr(self, field_name), minimum=0.0))


@dataclass
class RewardConfig:
    text: TextRewardConfig = field(default_factory=TextRewardConfig)
    image: ImageRewardConfig = field(default_factory=ImageRewardConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.text, TextRewardConfig):
            self.text = TextRewardConfig(**self.text)
        if not isinstance(self.image, ImageRewardConfig):
            self.image = ImageRewardConfig(**self.image)


@dataclass
class RandOptConfig:
    dry_run: bool = True
    output_dir: str = "outputs/randopt"
    iterations: int = 2
    num_candidates: int = 4
    top_k: int = 2
    noise_scale: float = 0.08
    base_adapter_path: str | None = None

    def __post_init__(self) -> None:
        self.dry_run = ensure_bool("dry_run", self.dry_run)
        self.output_dir = ensure_non_empty_string("output_dir", self.output_dir)
        self.iterations = ensure_int("iterations", self.iterations, minimum=1)
        self.num_candidates = ensure_int("num_candidates", self.num_candidates, minimum=1)
        self.top_k = ensure_int("top_k", self.top_k, minimum=1)
        ensure(self.top_k <= self.num_candidates, "top_k must be <= num_candidates")
        self.noise_scale = ensure_float("noise_scale", self.noise_scale, minimum=0.0)
        self.base_adapter_path = ensure_optional_string("base_adapter_path", self.base_adapter_path)


@dataclass
class EvaluationConfig:
    dry_run: bool = True
    output_path: str = "outputs/eval/report.json"
    comparison_models: list[str] = field(default_factory=lambda: ["baseline", "sft", "randopt"])
    max_samples: int = 12

    def __post_init__(self) -> None:
        self.dry_run = ensure_bool("dry_run", self.dry_run)
        self.output_path = ensure_non_empty_string("output_path", self.output_path)
        self.comparison_models = ensure_string_list("comparison_models", self.comparison_models, allow_empty=False)
        self.max_samples = ensure_int("max_samples", self.max_samples, minimum=1)


@dataclass
class InferenceConfig:
    predictor_type: str = "mock"
    adapter_path: str | None = None
    variant_adapter_paths: dict[str, str] = field(default_factory=dict)
    max_new_tokens: int = 512

    def __post_init__(self) -> None:
        self.predictor_type = ensure_choice("predictor_type", self.predictor_type, ("mock", "transformers"))
        self.adapter_path = ensure_optional_string("adapter_path", self.adapter_path)
        self.variant_adapter_paths = {
            ensure_non_empty_string("variant_adapter_paths key", key): ensure_non_empty_string(
                f"variant_adapter_paths[{key}]",
                value,
            )
            for key, value in ensure_mapping("variant_adapter_paths", self.variant_adapter_paths).items()
        }
        self.max_new_tokens = ensure_int("max_new_tokens", self.max_new_tokens, minimum=32)


@dataclass
class GenerationConfig:
    backend: str = "mock"
    script_executable: str = "python3"
    script_path: str | None = None
    script_args: list[str] = field(default_factory=list)
    script_workdir: str | None = None
    output_dir: str = "outputs/generated_images"
    request_timeout_sec: int = 120
    fallback_to_mock_if_unavailable: bool = True

    def __post_init__(self) -> None:
        self.backend = ensure_choice("backend", self.backend, ("mock", "script"))
        self.script_executable = ensure_non_empty_string("script_executable", self.script_executable)
        self.script_path = ensure_optional_string("script_path", self.script_path)
        self.script_args = ensure_string_list("script_args", self.script_args)
        self.script_workdir = ensure_optional_string("script_workdir", self.script_workdir)
        self.output_dir = ensure_non_empty_string("output_dir", self.output_dir)
        self.request_timeout_sec = ensure_int("request_timeout_sec", self.request_timeout_sec, minimum=1)
        self.fallback_to_mock_if_unavailable = ensure_bool(
            "fallback_to_mock_if_unavailable",
            self.fallback_to_mock_if_unavailable,
        )


@dataclass
class RuntimeConfig:
    project_name: str = "randopt_lora_prompt_gen"
    seed: int = 42
    paths: PathConfig = field(default_factory=PathConfig)
    data: DataConfig = field(default_factory=DataConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    randopt: RandOptConfig = field(default_factory=RandOptConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    notes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.project_name = ensure_non_empty_string("project_name", self.project_name)
        self.seed = ensure_int("seed", self.seed, minimum=0)
        if not isinstance(self.paths, PathConfig):
            self.paths = PathConfig(**self.paths)
        if not isinstance(self.data, DataConfig):
            self.data = DataConfig(**self.data)
        if not isinstance(self.sft, SFTConfig):
            self.sft = SFTConfig(**self.sft)
        if not isinstance(self.reward, RewardConfig):
            self.reward = RewardConfig(**self.reward)
        if not isinstance(self.randopt, RandOptConfig):
            self.randopt = RandOptConfig(**self.randopt)
        if not isinstance(self.evaluation, EvaluationConfig):
            self.evaluation = EvaluationConfig(**self.evaluation)
        if not isinstance(self.inference, InferenceConfig):
            self.inference = InferenceConfig(**self.inference)
        if not isinstance(self.generation, GenerationConfig):
            self.generation = GenerationConfig(**self.generation)
        self.notes = ensure_mapping("notes", self.notes)

    def to_dict(self) -> dict[str, Any]:
        return to_plain_data(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RuntimeConfig":
        return cls(**payload)


def default_runtime_config() -> RuntimeConfig:
    return RuntimeConfig()


def load_runtime_config(path: str | Path) -> RuntimeConfig:
    resolved = resolve_path(path)
    suffix = resolved.suffix.lower()
    if suffix == ".json":
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    elif suffix in {".yaml", ".yml"}:
        ensure(yaml is not None, "PyYAML is required to load YAML config files")
        payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported config format: {resolved}")
    return RuntimeConfig.from_dict(payload)


def save_runtime_config(config: RuntimeConfig, path: str | Path) -> Path:
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return resolved
