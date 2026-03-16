from __future__ import annotations

import json
import random
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from randopt_lora.config import RuntimeConfig
from randopt_lora.dataset.preparation import DatasetPreparer
from randopt_lora.dataset.schemas import EvaluationSample, RandOptRewardResult
from randopt_lora.evaluation.reward import RewardPipeline
from randopt_lora.generation.script_generator import build_image_generator
from randopt_lora.inference.service import InferenceService
from randopt_lora.utils.jsonl import write_json, write_jsonl
from randopt_lora.utils.logging import get_logger
from randopt_lora.utils.paths import ensure_dir, resolve_path

LOGGER = get_logger(__name__)


@dataclass
class LoRACandidate:
    candidate_id: str
    adapter_path: str
    iteration: int
    parent_adapter_path: str | None
    noise_scale: float
    target_modules: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "adapter_path": self.adapter_path,
            "iteration": self.iteration,
            "parent_adapter_path": self.parent_adapter_path,
            "noise_scale": self.noise_scale,
            "target_modules": self.target_modules,
            "metadata": self.metadata,
        }


class CandidateSampler(ABC):
    @abstractmethod
    def sample(self, iteration: int, num_candidates: int, base_adapter_path: str | None) -> list[LoRACandidate]:
        raise NotImplementedError


class MockLoRACandidateSampler(CandidateSampler):
    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self.random = random.Random(config.seed)

    def sample(self, iteration: int, num_candidates: int, base_adapter_path: str | None) -> list[LoRACandidate]:
        output_dir = ensure_dir(Path(self.config.randopt.output_dir) / "candidates" / f"iter_{iteration:03d}")
        candidates: list[LoRACandidate] = []
        for index in range(num_candidates):
            candidate_id = f"iter{iteration:03d}_cand{index:03d}"
            candidate_payload = {
                "type": "mock_lora_candidate",
                "iteration": iteration,
                "candidate_id": candidate_id,
                "parent_adapter_path": base_adapter_path,
                "reward_focus": self.random.choice(
                    ["文字位置合理性", "文字可渲染性", "空间层次", "载体匹配", "构图纯净度"]
                ),
                "text_position_bonus": round(self.random.uniform(0.0, 0.25), 4),
                "text_render_bonus": round(self.random.uniform(0.0, 0.25), 4),
                "scene_bonus": round(self.random.uniform(0.0, 0.2), 4),
                "noise_scale": self.config.randopt.noise_scale,
                "target_modules": self.config.sft.lora_target_modules,
            }
            adapter_path = Path(output_dir) / f"{candidate_id}.json"
            adapter_path.write_text(json.dumps(candidate_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            candidates.append(
                LoRACandidate(
                    candidate_id=candidate_id,
                    adapter_path=str(adapter_path),
                    iteration=iteration,
                    parent_adapter_path=base_adapter_path,
                    noise_scale=self.config.randopt.noise_scale,
                    target_modules=self.config.sft.lora_target_modules,
                    metadata=candidate_payload,
                )
            )
        return candidates


class RandOptRunner:
    def __init__(self, config: RuntimeConfig, sampler: CandidateSampler | None = None) -> None:
        self.config = config
        self.sampler = sampler or MockLoRACandidateSampler(config)
        self.reward_pipeline = RewardPipeline(
            config.reward,
            image_generator=build_image_generator(config.generation),
        )

    def _load_eval_samples(self) -> list[EvaluationSample]:
        prepared = DatasetPreparer(self.config).prepare()
        return prepared["enriched_samples"][: self.config.evaluation.max_samples]

    def _evaluate_candidate(self, candidate: LoRACandidate, samples: list[EvaluationSample]) -> dict[str, Any]:
        candidate_config = RuntimeConfig.from_dict(self.config.to_dict())
        candidate_config.inference.adapter_path = candidate.adapter_path
        candidate_config.inference.variant_adapter_paths = {
            **candidate_config.inference.variant_adapter_paths,
            "randopt": candidate.adapter_path,
        }
        service = InferenceService(candidate_config, model_variant="randopt")

        reward_results: list[RandOptRewardResult] = []
        for sample in samples:
            prediction, error_message = service.try_infer(sample.user_input)
            reward_results.append(
                self.reward_pipeline.evaluate_sample(
                    sample,
                    prediction,
                    candidate_id=candidate.candidate_id,
                    adapter_path=candidate.adapter_path,
                    error_message=error_message,
                )
            )
        aggregate_reward = round(mean(result.total_reward for result in reward_results), 4) if reward_results else 0.0
        return {
            "candidate": candidate,
            "aggregate_reward": aggregate_reward,
            "reward_results": reward_results,
        }

    def _export_best_checkpoint(self, candidate: LoRACandidate) -> str:
        source_path = resolve_path(candidate.adapter_path)
        output_dir = resolve_path(self.config.randopt.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if source_path.is_dir():
            best_path = output_dir / "best_adapter"
            if best_path.exists():
                if best_path.is_dir():
                    shutil.rmtree(best_path)
                else:
                    best_path.unlink()
            shutil.copytree(source_path, best_path)
            return str(best_path)

        suffix = source_path.suffix or ".bin"
        best_path = output_dir / f"best_adapter{suffix}"
        if best_path.exists():
            if best_path.is_dir():
                shutil.rmtree(best_path)
            else:
                best_path.unlink()
        shutil.copyfile(source_path, best_path)
        return str(best_path)

    def run(self) -> dict[str, Any]:
        samples = self._load_eval_samples()
        base_adapter_path = self.config.randopt.base_adapter_path
        leaderboard: list[dict[str, Any]] = []
        all_sample_rewards: list[dict[str, Any]] = []
        candidate_lookup: dict[str, LoRACandidate] = {}

        for iteration in range(1, self.config.randopt.iterations + 1):
            candidates = self.sampler.sample(iteration, self.config.randopt.num_candidates, base_adapter_path)
            iteration_results = [self._evaluate_candidate(candidate, samples) for candidate in candidates]
            ranked = sorted(iteration_results, key=lambda item: item["aggregate_reward"], reverse=True)
            top_candidates = ranked[: self.config.randopt.top_k]
            base_adapter_path = top_candidates[0]["candidate"].adapter_path

            leaderboard.extend(
                {
                    "iteration": iteration,
                    "candidate_id": item["candidate"].candidate_id,
                    "adapter_path": item["candidate"].adapter_path,
                    "aggregate_reward": item["aggregate_reward"],
                    "reward_focus": item["candidate"].metadata.get("reward_focus"),
                }
                for item in ranked
            )
            for item in ranked:
                candidate_lookup[item["candidate"].candidate_id] = item["candidate"]
            for item in ranked:
                all_sample_rewards.extend(result.to_dict() for result in item["reward_results"])

        best_record = max(leaderboard, key=lambda item: item["aggregate_reward"])
        best_candidate = candidate_lookup[best_record["candidate_id"]]
        best_adapter_path = self._export_best_checkpoint(best_candidate)
        leaderboard_path = write_json(f"{self.config.randopt.output_dir}/leaderboard.json", leaderboard)
        rewards_path = write_jsonl(f"{self.config.randopt.output_dir}/sample_rewards.jsonl", all_sample_rewards)
        summary = {
            "iterations": self.config.randopt.iterations,
            "num_candidates": self.config.randopt.num_candidates,
            "top_k": self.config.randopt.top_k,
            "best_candidate_id": best_candidate.candidate_id,
            "best_adapter_path": best_adapter_path,
            "leaderboard_path": str(leaderboard_path),
            "sample_rewards_path": str(rewards_path),
        }
        summary_path = write_json(f"{self.config.randopt.output_dir}/summary.json", summary)
        LOGGER.info("Wrote RandOpt summary to %s", summary_path)
        summary["summary_path"] = str(summary_path)
        return summary
