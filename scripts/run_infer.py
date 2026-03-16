from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.config import load_runtime_config
from randopt_lora.dataset.schemas import UserInputSample
from randopt_lora.inference.service import InferenceService


def load_user_input(args: argparse.Namespace) -> UserInputSample:
    if args.input_file:
        payload = json.loads(Path(args.input_file).read_text(encoding="utf-8"))
        return UserInputSample.from_dict(payload)
    if args.input_json:
        payload = json.loads(args.input_json)
        return UserInputSample.from_dict(payload)
    return UserInputSample(
        sample_id="demo-infer",
        user_request={"scene_type": "活动海报", "keywords": ["春日大促"]},
        summary="生成一张春日饮品活动海报，强调空间层次、主标题载体和画面纯净度。",
        keywords=["春日大促"],
        style_hint="通透商业海报",
        source="script_default",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run prompt inference and print strict JSON.")
    parser.add_argument("--config", default="configs/project.mock.json")
    parser.add_argument("--model-variant", default="baseline", choices=["baseline", "sft", "randopt"])
    parser.add_argument("--input-file")
    parser.add_argument("--input-json")
    args = parser.parse_args()

    config = load_runtime_config(args.config)
    user_input = load_user_input(args)
    service = InferenceService(config, model_variant=args.model_variant)
    print(json.dumps(service.infer_to_dict(user_input), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
