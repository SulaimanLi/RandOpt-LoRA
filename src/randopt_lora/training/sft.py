from __future__ import annotations

import json
import inspect
from pathlib import Path
from typing import Any

from randopt_lora.config import RuntimeConfig
from randopt_lora.dataset.preparation import DatasetPreparer
from randopt_lora.dataset.schemas import TrainingSample
from randopt_lora.utils.jsonl import load_jsonl_objects, write_json
from randopt_lora.utils.logging import get_logger
from randopt_lora.utils.paths import ensure_dir, resolve_path

LOGGER = get_logger(__name__)


class SFTLoRARunner:
    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config

    def _backend_status(self) -> dict[str, bool]:
        status: dict[str, bool] = {}
        for module_name in ("torch", "transformers", "peft", "trl", "datasets"):
            try:
                __import__(module_name)
                status[module_name] = True
            except ModuleNotFoundError:
                status[module_name] = False
        return status

    def _load_training_data(self) -> tuple[list[TrainingSample], list[TrainingSample]]:
        train_path = resolve_path(f"{self.config.paths.processed_dir}/train.jsonl")
        val_path = resolve_path(f"{self.config.paths.processed_dir}/val.jsonl")
        if not train_path.exists() or not val_path.exists():
            LOGGER.info("Processed train/val data missing; preparing dataset first.")
            DatasetPreparer(self.config).prepare()
        train_samples = load_jsonl_objects(train_path, TrainingSample.from_dict)
        val_samples = load_jsonl_objects(val_path, TrainingSample.from_dict)
        return train_samples, val_samples

    def _write_mock_adapter(self, train_samples: list[TrainingSample], val_samples: list[TrainingSample]) -> dict[str, Any]:
        output_dir = ensure_dir(self.config.sft.output_dir)
        adapter_payload = {
            "type": "mock_lora_adapter",
            "base_model_name": self.config.sft.base_model_name,
            "reward_focus": "文字位置合理性与文字可渲染性",
            "train_samples": len(train_samples),
            "val_samples": len(val_samples),
            "lora": {
                "r": self.config.sft.lora_r,
                "alpha": self.config.sft.lora_alpha,
                "dropout": self.config.sft.lora_dropout,
                "target_modules": self.config.sft.lora_target_modules,
            },
        }
        adapter_path = Path(output_dir) / "mock_adapter.json"
        adapter_path.write_text(json.dumps(adapter_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        summary_path = write_json(
            Path(output_dir) / "training_summary.json",
            {
                "mode": "dry_run",
                "adapter_path": str(adapter_path),
                "backend_status": self._backend_status(),
                "train_samples": len(train_samples),
                "val_samples": len(val_samples),
                "base_model_name": self.config.sft.base_model_name,
            },
        )
        return {"adapter_path": str(adapter_path), "summary_path": str(summary_path), "mode": "dry_run"}

    def _run_real_training(self, train_samples: list[TrainingSample], val_samples: list[TrainingSample]) -> dict[str, Any]:
        from datasets import Dataset  # pragma: no cover - optional dependency
        from peft import LoraConfig  # pragma: no cover - optional dependency
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments  # pragma: no cover
        from trl import SFTTrainer  # pragma: no cover - optional dependency

        tokenizer = AutoTokenizer.from_pretrained(self.config.sft.base_model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(self.config.sft.base_model_name, trust_remote_code=True)
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

        def to_text_record(sample: TrainingSample) -> dict[str, str]:
            rendered = tokenizer.apply_chat_template(
                [message.to_dict() for message in sample.messages],
                tokenize=False,
                add_generation_prompt=False,
            )
            return {"text": rendered}

        train_dataset = Dataset.from_list([to_text_record(sample) for sample in train_samples])
        eval_dataset = Dataset.from_list([to_text_record(sample) for sample in val_samples]) if val_samples else None

        peft_config = LoraConfig(
            r=self.config.sft.lora_r,
            lora_alpha=self.config.sft.lora_alpha,
            lora_dropout=self.config.sft.lora_dropout,
            target_modules=self.config.sft.lora_target_modules,
            task_type="CAUSAL_LM",
        )
        training_arg_signature = inspect.signature(TrainingArguments.__init__)
        evaluation_key = "eval_strategy" if "eval_strategy" in training_arg_signature.parameters else "evaluation_strategy"
        training_arg_kwargs = {
            "output_dir": self.config.sft.output_dir,
            "per_device_train_batch_size": self.config.sft.per_device_train_batch_size,
            "per_device_eval_batch_size": self.config.sft.per_device_train_batch_size,
            "gradient_accumulation_steps": self.config.sft.gradient_accumulation_steps,
            "learning_rate": self.config.sft.learning_rate,
            "num_train_epochs": self.config.sft.num_train_epochs,
            "logging_steps": 1,
            "save_strategy": "epoch",
            evaluation_key: "epoch" if eval_dataset is not None else "no",
            "report_to": [],
        }
        training_args = TrainingArguments(**training_arg_kwargs)
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            peft_config=peft_config,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            dataset_text_field="text",
            max_seq_length=self.config.sft.max_seq_length,
        )
        trainer.train()
        trainer.save_model(self.config.sft.output_dir)
        summary_path = write_json(
            f"{self.config.sft.output_dir}/training_summary.json",
            {
                "mode": "real_training",
                "backend_status": self._backend_status(),
                "train_samples": len(train_samples),
                "val_samples": len(val_samples),
                "output_dir": self.config.sft.output_dir,
            },
        )
        return {"adapter_path": self.config.sft.output_dir, "summary_path": str(summary_path), "mode": "real_training"}

    def run(self) -> dict[str, Any]:
        train_samples, val_samples = self._load_training_data()
        backend_status = self._backend_status()
        if self.config.sft.dry_run or not all(backend_status.values()):
            LOGGER.warning("SFT running in dry-run mode. Backend status: %s", backend_status)
            return self._write_mock_adapter(train_samples, val_samples)
        return self._run_real_training(train_samples, val_samples)
