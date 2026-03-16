from __future__ import annotations

from typing import Any

from randopt_lora.config import RuntimeConfig
from randopt_lora.dataset.schemas import PromptOutput, UserInputSample
from randopt_lora.inference.predictor import BasePredictor, build_predictor
from randopt_lora.utils.logging import get_logger
from randopt_lora.utils.paths import resolve_path
from randopt_lora.utils.system_prompt import load_system_prompt

LOGGER = get_logger(__name__)


class InferenceService:
    def __init__(self, config: RuntimeConfig, model_variant: str = "baseline", predictor: BasePredictor | None = None) -> None:
        self.config = config
        self.model_variant = model_variant
        self.prompt_resolution = load_system_prompt(config.paths.system_prompt_path)
        self.adapter_path = self._resolve_adapter_path()
        self.predictor = predictor or build_predictor(
            predictor_type=config.inference.predictor_type,
            base_model_name=config.sft.base_model_name,
            adapter_path=self.adapter_path,
            max_new_tokens=config.inference.max_new_tokens,
        )

    def _resolve_adapter_path(self) -> str | None:
        variant = self.model_variant.lower()
        variant_paths = self.config.inference.variant_adapter_paths
        if variant in variant_paths:
            return variant_paths[variant]
        if variant == "baseline":
            return None
        if variant == "sft":
            mock_adapter_path = resolve_path(f"{self.config.sft.output_dir}/mock_adapter.json")
            if mock_adapter_path.exists():
                return str(mock_adapter_path)
            trained_adapter_path = resolve_path(self.config.sft.output_dir)
            if trained_adapter_path.exists():
                return str(trained_adapter_path)
        if variant == "randopt":
            best_adapter_file = resolve_path(f"{self.config.randopt.output_dir}/best_adapter.json")
            if best_adapter_file.exists():
                return str(best_adapter_file)
            best_adapter_dir = resolve_path(f"{self.config.randopt.output_dir}/best_adapter")
            if best_adapter_dir.exists():
                return str(best_adapter_dir)
        return self.config.inference.adapter_path

    def infer(self, user_input: UserInputSample | dict[str, Any]) -> PromptOutput:
        sample = user_input if isinstance(user_input, UserInputSample) else UserInputSample.from_dict(user_input)
        return self.predictor.predict(
            user_input=sample,
            system_prompt_text=self.prompt_resolution.text,
            model_variant=self.model_variant,
        )

    def try_infer(self, user_input: UserInputSample | dict[str, Any]) -> tuple[PromptOutput | None, str | None]:
        try:
            return self.infer(user_input), None
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            LOGGER.warning("Inference failed for model_variant=%s: %s", self.model_variant, message)
            return None, message

    def infer_to_dict(self, user_input: UserInputSample | dict[str, Any]) -> dict[str, str]:
        return self.infer(user_input).to_dict()
