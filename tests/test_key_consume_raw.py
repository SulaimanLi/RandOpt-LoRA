from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.dataset.preparation import DatasetPreparer
from tests.helpers import build_test_config


class KeyConsumeRawTest(unittest.TestCase):
    def test_key_consume_schema_is_coerced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            raw_path = tmp_path / "data" / "key_consume.jsonl"
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "key_consumption_scenarios": "大学校园里",
                                "key_commodities": ["手机", "骨传导耳机"],
                                "keywords": "学生党闭眼入",
                            },
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            {
                                "key_consumption_scenarios": "路边摊位",
                                "key_commodities": ["牛肉粿条汤"],
                                "keywords": "深夜续命汤",
                            },
                            ensure_ascii=False,
                        ),
                    ]
                ),
                encoding="utf-8",
            )

            config = build_test_config(tmp_path)
            config.data.source_mode = "raw"
            config.data.source_jsonl = str(raw_path)
            result = DatasetPreparer(config).prepare()
            sample = result["enriched_samples"][0]
            self.assertEqual(sample.user_input.keywords, ["学生党闭眼入"])
            self.assertEqual(sample.user_input.metadata["input_schema"], "key_consume_v1")
            self.assertIn("大学校园里", sample.user_input.summary)
            self.assertNotIn("学生党闭眼入", sample.user_input.summary)


if __name__ == "__main__":
    unittest.main()
