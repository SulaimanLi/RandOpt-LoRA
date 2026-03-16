from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.config import load_runtime_config
from randopt_lora.dataset.mock_data import MockDataGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description="Build mock JSONL data for prompt generation.")
    parser.add_argument("--config", default="configs/project.mock.json")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--output", default="data/mock/mock_eval_samples.jsonl")
    args = parser.parse_args()

    config = load_runtime_config(args.config)
    bundle = MockDataGenerator(seed=config.seed).export(output_path=args.output, count=args.count)
    print(f"mock_path={bundle.path}")
    print(f"sample_count={len(bundle.samples)}")


if __name__ == "__main__":
    main()
