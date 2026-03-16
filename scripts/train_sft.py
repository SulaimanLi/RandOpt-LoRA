from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.config import load_runtime_config
from randopt_lora.training.sft import SFTLoRARunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SFT-LoRA training or dry-run.")
    parser.add_argument("--config", default="configs/project.mock.json")
    args = parser.parse_args()

    config = load_runtime_config(args.config)
    summary = SFTLoRARunner(config).run()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
