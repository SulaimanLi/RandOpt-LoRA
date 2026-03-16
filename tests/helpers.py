from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.config import RuntimeConfig, default_runtime_config


def build_test_config(tmp_path: Path) -> RuntimeConfig:
    config = RuntimeConfig.from_dict(default_runtime_config().to_dict())
    config.paths.raw_dir = str(tmp_path / "data" / "raw")
    config.paths.intermediate_dir = str(tmp_path / "data" / "intermediate")
    config.paths.processed_dir = str(tmp_path / "data" / "processed")
    config.paths.mock_dir = str(tmp_path / "data" / "mock")
    config.paths.output_dir = str(tmp_path / "outputs")
    config.paths.system_prompt_path = str(tmp_path / "missing_system_prompt.md")
    config.data.source_mode = "mock"
    config.data.source_jsonl = str(tmp_path / "data" / "mock" / "mock_eval_samples.jsonl")
    config.data.sample_limit = 8
    config.sft.output_dir = str(tmp_path / "outputs" / "sft")
    config.randopt.output_dir = str(tmp_path / "outputs" / "randopt")
    config.randopt.base_adapter_path = str(tmp_path / "outputs" / "sft" / "mock_adapter.json")
    config.evaluation.output_path = str(tmp_path / "outputs" / "eval" / "report.json")
    config.inference.adapter_path = str(tmp_path / "outputs" / "randopt" / "best_adapter.json")
    config.inference.variant_adapter_paths = {
        "sft": str(tmp_path / "outputs" / "sft" / "mock_adapter.json"),
        "randopt": str(tmp_path / "outputs" / "randopt" / "best_adapter.json"),
    }
    config.generation.output_dir = str(tmp_path / "outputs" / "generated_images")
    return config
