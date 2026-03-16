from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.config import load_runtime_config
from randopt_lora.dataset.preparation import DatasetPreparer
from randopt_lora.dataset.reporting import render_data_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/val/test JSONL from raw or mock data.")
    parser.add_argument("--config", default="configs/project.mock.json")
    args = parser.parse_args()

    config = load_runtime_config(args.config)
    result = DatasetPreparer(config).prepare()
    print(render_data_report(result["stats"]))
    print(f"stats_path={result['stats_path']}")


if __name__ == "__main__":
    main()
