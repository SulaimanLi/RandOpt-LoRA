from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

ONE_BY_ONE_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO7Z0fkAAAAASUVORK5CYII="
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Template local image generation script.")
    parser.add_argument("--request-json", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    request = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
    image_path = Path(request["output_image_path"])
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(ONE_BY_ONE_PNG)

    response_payload = {
        "image_path": str(image_path),
        "metadata": {
            "mode": "script_mock",
            "sample_id": request.get("sample_id"),
            "candidate_id": request.get("candidate_id"),
            "prompt_length": len(request.get("prompt_output", {}).get("prompt", "")),
        },
    }
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(response_payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
