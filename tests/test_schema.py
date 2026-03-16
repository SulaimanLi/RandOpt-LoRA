from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.dataset.schemas import ABCStructuredAnnotation, PromptOutput, UserInputSample
from randopt_lora.utils.validation import ValidationError


class SchemaTest(unittest.TestCase):
    def test_prompt_output_rejects_extra_keys(self) -> None:
        with self.assertRaises(ValidationError):
            PromptOutput.from_dict({"prompt": "x", "negative_prompt": "", "extra": 1})

    def test_user_input_validation(self) -> None:
        sample = UserInputSample(
            sample_id="u1",
            user_request={"scene": "海报"},
            summary="制作一张海报",
            keywords=["春日大促", "春日大促"],
            source="unit",
        )
        self.assertEqual(sample.keywords, ["春日大促"])

    def test_annotation_schema(self) -> None:
        annotation = ABCStructuredAnnotation(
            keyword_display_mode="A_show",
            keyword_display_reason="有自然标题区",
            difficulty_bucket="medium",
            source="unit",
        )
        self.assertEqual(annotation.keyword_display_mode, "A_show")


if __name__ == "__main__":
    unittest.main()
