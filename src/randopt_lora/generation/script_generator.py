from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from randopt_lora.config import GenerationConfig
from randopt_lora.dataset.schemas import EvaluationSample, PromptOutput
from randopt_lora.generation.interfaces import GeneratedImageArtifact, ImageGenerator, MockImageGenerator
from randopt_lora.utils.logging import get_logger
from randopt_lora.utils.paths import ensure_dir, resolve_path

LOGGER = get_logger(__name__)


class ScriptImageGenerator(ImageGenerator):
    def __init__(self, config: GenerationConfig, fallback_generator: ImageGenerator | None = None) -> None:
        self.config = config
        self.fallback_generator = fallback_generator or MockImageGenerator()

    def _fallback(
        self,
        sample: EvaluationSample,
        prediction: PromptOutput,
        candidate_id: str | None,
        reason: str,
    ) -> GeneratedImageArtifact:
        LOGGER.warning("Falling back to MockImageGenerator: %s", reason)
        artifact = self.fallback_generator.generate(sample=sample, prediction=prediction, candidate_id=candidate_id)
        artifact.metadata = {**artifact.metadata, "fallback_reason": reason, "runner_backend": "mock_fallback"}
        return artifact

    def generate(
        self,
        sample: EvaluationSample,
        prediction: PromptOutput,
        candidate_id: str | None = None,
    ) -> GeneratedImageArtifact:
        script_path = resolve_path(self.config.script_path) if self.config.script_path else None
        if script_path is None or not script_path.exists():
            reason = f"script_path is not configured or not found: {self.config.script_path}"
            if self.config.fallback_to_mock_if_unavailable:
                return self._fallback(sample, prediction, candidate_id, reason)
            raise FileNotFoundError(reason)

        request_stem = f"{sample.sample_id}_{candidate_id or 'default'}"
        request_dir = ensure_dir(Path(self.config.output_dir) / "requests")
        response_dir = ensure_dir(Path(self.config.output_dir) / "responses")
        image_dir = ensure_dir(Path(self.config.output_dir) / "images")
        request_path = Path(request_dir) / f"{request_stem}.json"
        response_path = Path(response_dir) / f"{request_stem}.json"
        image_path = Path(image_dir) / f"{request_stem}.png"

        request_payload: dict[str, Any] = {
            "sample_id": sample.sample_id,
            "candidate_id": candidate_id or "default",
            "output_image_path": str(image_path),
            "prompt_output": prediction.to_dict(),
            "user_input": sample.user_input.to_dict(),
            "annotation": sample.annotation.to_dict() if sample.annotation else None,
            "metadata": sample.metadata,
        }
        request_path.write_text(json.dumps(request_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        command = [
            self.config.script_executable,
            str(script_path),
            "--request-json",
            str(request_path),
            "--output-json",
            str(response_path),
            *self.config.script_args,
        ]
        workdir = resolve_path(self.config.script_workdir) if self.config.script_workdir else None

        try:
            completed = subprocess.run(
                command,
                cwd=str(workdir) if workdir else None,
                capture_output=True,
                text=True,
                timeout=self.config.request_timeout_sec,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            reason = f"script invocation failed: {type(exc).__name__}: {exc}"
            if self.config.fallback_to_mock_if_unavailable:
                return self._fallback(sample, prediction, candidate_id, reason)
            raise RuntimeError(reason) from exc

        if completed.returncode != 0:
            reason = (
                f"script returned non-zero exit code {completed.returncode}: "
                f"{completed.stderr.strip() or completed.stdout.strip()}"
            )
            if self.config.fallback_to_mock_if_unavailable:
                return self._fallback(sample, prediction, candidate_id, reason)
            raise RuntimeError(reason)

        response_payload: dict[str, Any] = {}
        if response_path.exists():
            try:
                response_payload = json.loads(response_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                reason = f"script wrote invalid response JSON: {exc}"
                if self.config.fallback_to_mock_if_unavailable:
                    return self._fallback(sample, prediction, candidate_id, reason)
                raise RuntimeError(reason) from exc

        final_image_path_raw = response_payload.get("image_path", str(image_path))
        final_image_path = Path(final_image_path_raw)
        if not final_image_path.is_absolute():
            base_dir = workdir if workdir is not None else Path.cwd()
            final_image_path = (base_dir / final_image_path).resolve()
        if not final_image_path.exists():
            reason = f"script completed but image path does not exist: {final_image_path}"
            if self.config.fallback_to_mock_if_unavailable:
                return self._fallback(sample, prediction, candidate_id, reason)
            raise FileNotFoundError(reason)

        return GeneratedImageArtifact(
            sample_id=sample.sample_id,
            image_ref=str(final_image_path),
            prompt_output=prediction,
            metadata={
                "runner_backend": "script",
                "candidate_id": candidate_id or "default",
                "request_json": str(request_path),
                "response_json": str(response_path),
                "stdout": completed.stdout.strip(),
                "stderr": completed.stderr.strip(),
                "script_path": str(script_path),
                "response_metadata": response_payload.get("metadata", {}),
            },
        )


def build_image_generator(config: GenerationConfig) -> ImageGenerator:
    if config.backend == "script":
        return ScriptImageGenerator(config)
    return MockImageGenerator()
