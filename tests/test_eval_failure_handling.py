from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from randopt_lora.evaluation.evaluator import UnifiedEvaluator
from randopt_lora.inference.service import InferenceService
from tests.helpers import build_test_config


class EvalFailureHandlingTest(unittest.TestCase):
    def test_eval_continues_when_inference_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = build_test_config(Path(tmp_dir))

            def fail_try_infer(self: InferenceService, user_input):  # type: ignore[no-untyped-def]
                return None, "ValueError: invalid json"

            with patch.object(InferenceService, "try_infer", fail_try_infer):
                report = UnifiedEvaluator(config).compare_models()

            baseline = report["models"]["baseline"]["aggregate"]
            self.assertEqual(baseline["json_valid_rate"], 0.0)
            self.assertEqual(baseline["mean_total_reward"], 0.0)


if __name__ == "__main__":
    unittest.main()
