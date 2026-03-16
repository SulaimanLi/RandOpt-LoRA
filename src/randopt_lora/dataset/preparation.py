from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from randopt_lora.annotation.auto_annotator import AutoAnnotator
from randopt_lora.config import RuntimeConfig
from randopt_lora.dataset.mock_data import MockDataGenerator
from randopt_lora.dataset.reference_builder import RuleBasedReferenceBuilder
from randopt_lora.dataset.schemas import (
    ABCStructuredAnnotation,
    ChatMessage,
    EvaluationSample,
    PromptOutput,
    TrainingSample,
    UserInputSample,
)
from randopt_lora.utils.jsonl import load_jsonl_objects, read_jsonl, write_json, write_jsonl
from randopt_lora.utils.logging import get_logger
from randopt_lora.utils.paths import ensure_dir, resolve_path
from randopt_lora.utils.system_prompt import load_system_prompt

LOGGER = get_logger(__name__)


def normalize_keywords(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()] if str(value).strip() else []


def normalize_commodities(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def infer_style_hint(record: dict[str, Any]) -> str | None:
    if record.get("style_hint"):
        return str(record["style_hint"]).strip() or None
    scenario = str(record.get("key_consumption_scenarios", ""))
    if any(token in scenario for token in ("路边", "摊位", "夜市")):
        return "纪实夜市美食摄影"
    if "商场" in scenario:
        return "高质感商场广告视觉"
    if any(token in scenario for token in ("大学", "校园")):
        return "年轻生活方式拼贴海报"
    if any(token in scenario for token in ("家里", "沙发")):
        return "居家生活方式随拍"
    return None


def build_summary_from_record(record: dict[str, Any]) -> str:
    scenario = str(record.get("key_consumption_scenarios", "")).strip()
    commodities = normalize_commodities(record.get("key_commodities"))
    commodity_text = "、".join(commodities) if commodities else "核心商品"
    if scenario:
        return (
            f"在{scenario}围绕{commodity_text}构建中文消费场景视觉，"
            "突出消费动机与主体商品关系，并保留可供后续文案承载的营销空间。"
        )
    return str(record.get("summary", str(record)[:120]))


def format_user_payload(user_input: UserInputSample) -> str:
    payload = {
        "sample_id": user_input.sample_id,
        "summary": user_input.summary,
        "keywords": user_input.keywords,
        "style_hint": user_input.style_hint,
        "language": user_input.language,
        "user_request": user_input.user_request,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_messages(system_prompt_text: str, user_input: UserInputSample, target_output: PromptOutput) -> list[ChatMessage]:
    return [
        ChatMessage(role="system", content=system_prompt_text),
        ChatMessage(role="user", content=format_user_payload(user_input)),
        ChatMessage(role="assistant", content=target_output.to_json_string()),
    ]


def coerce_eval_sample(record: dict[str, Any], index: int) -> EvaluationSample:
    if "user_input" in record:
        return EvaluationSample.from_dict(record)

    sample_id = record.get("sample_id", f"raw-{index:03d}")
    is_key_consume_schema = "key_consumption_scenarios" in record or "key_commodities" in record
    normalized_keywords = normalize_keywords(record.get("keywords", record.get("keyword")))
    normalized_commodities = normalize_commodities(record.get("key_commodities"))
    metadata = {
        **record.get("metadata", {}),
        "input_schema": "key_consume_v1" if is_key_consume_schema else record.get("metadata", {}).get("input_schema", "generic"),
    }
    tags = list(record.get("tags", []))
    if is_key_consume_schema:
        tags.extend(["key_consume", str(record.get("key_consumption_scenarios", "")).strip()])
    tags = [tag for tag in dict.fromkeys(tags) if tag]
    user_input = UserInputSample(
        sample_id=sample_id,
        user_request=record.get("user_request", {**record, "normalized_commodities": normalized_commodities, "normalized_keywords": normalized_keywords}),
        summary=record.get("summary") or build_summary_from_record(record),
        keywords=normalized_keywords or normalize_keywords(record.get("user_request", {}).get("keywords", [])),
        style_hint=infer_style_hint(record),
        source=record.get("source", "key_consume" if is_key_consume_schema else "raw"),
        metadata=metadata,
    )
    reference_output = None
    if record.get("reference_output"):
        reference_output = PromptOutput.from_dict(record["reference_output"])
    annotation = None
    if record.get("annotation"):
        annotation = ABCStructuredAnnotation.from_dict(record["annotation"])
    return EvaluationSample(
        sample_id=sample_id,
        user_input=user_input,
        reference_output=reference_output,
        annotation=annotation,
        tags=tags,
        metadata=metadata,
    )


def training_sample_to_evaluation_sample(sample: TrainingSample) -> EvaluationSample:
    tags = sample.metadata.get("tags", []) if isinstance(sample.metadata.get("tags", []), list) else []
    return EvaluationSample(
        sample_id=sample.sample_id,
        user_input=sample.user_input,
        reference_output=sample.target_output,
        annotation=sample.annotation,
        tags=tags,
        metadata=sample.metadata,
    )


def _lookup_nested_value(root: Any, parts: list[str]) -> Any:
    current = root
    for part in parts:
        if isinstance(current, dict):
            current = current.get(part)
        else:
            current = getattr(current, part, None)
        if current is None:
            return None
    return current


class DatasetPreparer:
    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self.annotator = AutoAnnotator()
        self.reference_builder = RuleBasedReferenceBuilder()

    def load_source_samples(self) -> list[EvaluationSample]:
        source_path = self.config.data.source_jsonl
        source_mode = self.config.data.source_mode
        if source_mode == "mock" and (not source_path or not resolve_path(source_path).exists()):
            source_path = MockDataGenerator(seed=self.config.seed).export(
                output_path=f"{self.config.paths.mock_dir}/mock_eval_samples.jsonl",
                count=self.config.data.sample_limit,
            ).path

        if source_path and resolve_path(source_path).exists():
            LOGGER.info("Loading source samples from %s", source_path)
            records = read_jsonl(source_path)
            if source_mode == "processed":
                samples: list[EvaluationSample] = []
                for index, record in enumerate(records):
                    if "target_output" in record and "messages" in record:
                        samples.append(training_sample_to_evaluation_sample(TrainingSample.from_dict(record)))
                    else:
                        samples.append(coerce_eval_sample(record, index))
                return samples
            return [coerce_eval_sample(record, index) for index, record in enumerate(records)]

        if self.config.data.generate_mock_if_missing:
            LOGGER.warning("Source data missing; generating mock dataset because generate_mock_if_missing=true")
            return MockDataGenerator(seed=self.config.seed).build_samples(count=self.config.data.sample_limit)
        raise FileNotFoundError(f"Unable to locate source dataset at {source_path}")

    def enrich_samples(self, samples: list[EvaluationSample]) -> list[EvaluationSample]:
        prompt_resolution = load_system_prompt(self.config.paths.system_prompt_path)
        enriched: list[EvaluationSample] = []
        for sample in samples[: self.config.data.sample_limit]:
            annotation = sample.annotation or self.annotator.annotate(
                user_input=sample.user_input,
                reference_output=sample.reference_output,
                system_prompt_text=prompt_resolution.text,
            )
            reference_output = sample.reference_output or self.reference_builder.build(sample.user_input, annotation)
            enriched.append(
                EvaluationSample(
                    sample_id=sample.sample_id,
                    user_input=sample.user_input,
                    reference_output=reference_output,
                    annotation=annotation,
                    tags=sample.tags,
                    metadata={**sample.metadata, "system_prompt_is_mock": prompt_resolution.is_mock},
                )
            )
        intermediate_path = f"{self.config.paths.intermediate_dir}/annotated_samples.jsonl"
        write_jsonl(intermediate_path, [sample.to_dict() for sample in enriched])
        LOGGER.info("Wrote enriched samples to %s", intermediate_path)
        return enriched

    def split_samples(self, samples: list[EvaluationSample]) -> dict[str, list[EvaluationSample]]:
        split_config = self.config.data.split
        randomizer = random.Random(split_config.random_seed)
        buckets: dict[str, list[EvaluationSample]] = defaultdict(list)
        for sample in samples:
            bucket_value = self._resolve_bucket_value(sample, split_config.bucket_by)
            buckets[bucket_value].append(sample)

        split_map: dict[str, list[EvaluationSample]] = {"train": [], "val": [], "test": []}
        for bucket_samples in buckets.values():
            shuffled = list(bucket_samples)
            randomizer.shuffle(shuffled)
            count = len(shuffled)
            train_cut = max(1, round(count * split_config.train_ratio)) if count > 1 else count
            val_cut = round(count * split_config.val_ratio)
            if train_cut + val_cut > count:
                val_cut = max(0, count - train_cut)
            split_map["train"].extend(shuffled[:train_cut])
            split_map["val"].extend(shuffled[train_cut : train_cut + val_cut])
            split_map["test"].extend(shuffled[train_cut + val_cut :])

        total_count = sum(len(items) for items in split_map.values())
        if total_count >= 2 and not split_map["test"] and len(split_map["train"]) > 1:
            split_map["test"].append(split_map["train"].pop())
        if total_count >= 3 and not split_map["val"] and len(split_map["train"]) > 1:
            split_map["val"].append(split_map["train"].pop())
        if not split_map["train"]:
            if split_map["val"]:
                split_map["train"].append(split_map["val"].pop())
            elif split_map["test"]:
                split_map["train"].append(split_map["test"].pop())
        return split_map

    def _resolve_bucket_value(self, sample: EvaluationSample, bucket_by: str) -> str:
        if bucket_by == "difficulty_bucket":
            return sample.annotation.difficulty_bucket if sample.annotation else "medium"
        if bucket_by == "keyword_display_mode":
            return sample.annotation.keyword_display_mode if sample.annotation else "unknown"
        if bucket_by == "source":
            return sample.user_input.source
        if bucket_by.startswith("annotation."):
            value = _lookup_nested_value(sample.annotation, bucket_by.split(".")[1:])
        elif bucket_by.startswith("user_input."):
            value = _lookup_nested_value(sample.user_input, bucket_by.split(".")[1:])
        elif bucket_by.startswith("metadata."):
            value = _lookup_nested_value(sample.metadata, bucket_by.split(".")[1:])
        else:
            value = _lookup_nested_value(sample, bucket_by.split("."))
        if value is None:
            return sample.annotation.difficulty_bucket if sample.annotation else "medium"
        normalized = str(value).strip()
        return normalized or (sample.annotation.difficulty_bucket if sample.annotation else "medium")

    def build_training_splits(self, samples_by_split: dict[str, list[EvaluationSample]]) -> dict[str, list[TrainingSample]]:
        prompt_resolution = load_system_prompt(self.config.paths.system_prompt_path)
        training_splits: dict[str, list[TrainingSample]] = {}
        for split_name, samples in samples_by_split.items():
            training_samples: list[TrainingSample] = []
            for sample in samples:
                assert sample.reference_output is not None
                assert sample.annotation is not None
                training_samples.append(
                    TrainingSample(
                        sample_id=sample.sample_id,
                        user_input=sample.user_input,
                        target_output=sample.reference_output,
                        annotation=sample.annotation,
                        split=split_name,
                        messages=build_messages(prompt_resolution.text, sample.user_input, sample.reference_output),
                        system_prompt_path=prompt_resolution.path,
                        metadata=sample.metadata,
                    )
                )
            training_splits[split_name] = training_samples
        return training_splits

    def compute_stats(
        self,
        enriched_samples: list[EvaluationSample],
        training_splits: dict[str, list[TrainingSample]],
        system_prompt_is_mock: bool,
    ) -> dict[str, Any]:
        keyword_mode_counts = Counter(
            sample.annotation.keyword_display_mode for sample in enriched_samples if sample.annotation is not None
        )
        difficulty_counts = Counter(
            sample.annotation.difficulty_bucket for sample in enriched_samples if sample.annotation is not None
        )
        carrier_count = sum(len(sample.annotation.natural_text_carriers) for sample in enriched_samples if sample.annotation is not None)
        clean_region_count = sum(len(sample.annotation.clean_no_text_regions) for sample in enriched_samples if sample.annotation is not None)
        low_confidence_count = sum(1 for sample in enriched_samples if sample.annotation and sample.annotation.low_confidence)

        stats = {
            "total_samples": len(enriched_samples),
            "split_sizes": {split: len(items) for split, items in training_splits.items()},
            "keyword_display_mode_counts": dict(keyword_mode_counts),
            "difficulty_bucket_counts": dict(difficulty_counts),
            "average_keyword_count": round(
                sum(len(sample.user_input.keywords) for sample in enriched_samples) / max(len(enriched_samples), 1),
                3,
            ),
            "average_carrier_count": round(carrier_count / max(len(enriched_samples), 1), 3),
            "average_clean_region_count": round(clean_region_count / max(len(enriched_samples), 1), 3),
            "low_confidence_rate": round(low_confidence_count / max(len(enriched_samples), 1), 3),
            "system_prompt_is_mock": system_prompt_is_mock,
        }
        return stats

    def export_training_splits(self, training_splits: dict[str, list[TrainingSample]]) -> dict[str, str]:
        output_paths: dict[str, str] = {}
        for split_name, records in training_splits.items():
            path = f"{self.config.paths.processed_dir}/{split_name}.jsonl"
            write_jsonl(path, [record.to_dict() for record in records])
            output_paths[split_name] = path
            LOGGER.info("Exported %s samples to %s", len(records), path)
        return output_paths

    def prepare(self) -> dict[str, Any]:
        ensure_dir(self.config.paths.intermediate_dir)
        ensure_dir(self.config.paths.processed_dir)
        ensure_dir(Path(self.config.paths.output_dir) / "reports")

        source_samples = self.load_source_samples()
        enriched_samples = self.enrich_samples(source_samples)
        split_samples = self.split_samples(enriched_samples)
        training_splits = self.build_training_splits(split_samples)
        output_paths = self.export_training_splits(training_splits)
        prompt_resolution = load_system_prompt(self.config.paths.system_prompt_path)
        stats = self.compute_stats(enriched_samples, training_splits, prompt_resolution.is_mock)
        stats_path = write_json(f"{self.config.paths.output_dir}/reports/data_stats.json", stats)
        LOGGER.info("Wrote data stats to %s", stats_path)
        return {
            "enriched_samples": enriched_samples,
            "training_splits": training_splits,
            "output_paths": output_paths,
            "stats": stats,
            "stats_path": str(stats_path),
        }
