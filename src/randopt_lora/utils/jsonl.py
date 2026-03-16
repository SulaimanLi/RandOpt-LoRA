from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, TypeVar

from randopt_lora.utils.paths import ensure_dir, resolve_path

T = TypeVar("T")


def read_json(path: str | Path) -> Any:
    with resolve_path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: Any) -> Path:
    target = resolve_path(path)
    ensure_dir(target.parent)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return target


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with resolve_path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def write_jsonl(path: str | Path, records: list[Any]) -> Path:
    target = resolve_path(path)
    ensure_dir(target.parent)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return target


def load_jsonl_objects(path: str | Path, loader: Callable[[dict[str, Any]], T]) -> list[T]:
    return [loader(record) for record in read_jsonl(path)]
