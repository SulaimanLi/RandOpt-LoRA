from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.config import load_runtime_config
from randopt_lora.evaluation.evaluator import UnifiedEvaluator


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified text/image evaluation in mock or real mode.")
    parser.add_argument("--config", default="configs/project.mock.json")
    args = parser.parse_args()

    config = load_runtime_config(args.config)
    report = UnifiedEvaluator(config).compare_models()
    aggregate = {name: payload["aggregate"] for name, payload in report["models"].items()}
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))
    print(f"report_path={report['output_path']}")


if __name__ == "__main__":
    main()
