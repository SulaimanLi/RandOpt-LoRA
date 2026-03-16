from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Any


class ValidationError(ValueError):
    """Raised when a schema or config object is invalid."""


def ensure(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def ensure_non_empty_string(name: str, value: Any, *, allow_blank: bool = False) -> str:
    ensure(isinstance(value, str), f"{name} must be a string")
    normalized = value.strip()
    if allow_blank:
        return normalized
    ensure(bool(normalized), f"{name} must not be empty")
    return normalized


def ensure_mapping(name: str, value: Any, *, allow_empty: bool = True) -> dict[str, Any]:
    ensure(isinstance(value, Mapping), f"{name} must be a mapping")
    normalized = dict(value)
    if not allow_empty:
        ensure(bool(normalized), f"{name} must not be empty")
    return normalized


def ensure_string_list(name: str, value: Any, *, allow_empty: bool = True) -> list[str]:
    ensure(isinstance(value, Sequence) and not isinstance(value, (str, bytes)), f"{name} must be a list of strings")
    items: list[str] = []
    seen: set[str] = set()
    for item in value:
        normalized = ensure_non_empty_string(f"{name}[]", item)
        if normalized not in seen:
            items.append(normalized)
            seen.add(normalized)
    if not allow_empty:
        ensure(bool(items), f"{name} must not be empty")
    return items


def ensure_bool(name: str, value: Any) -> bool:
    ensure(isinstance(value, bool), f"{name} must be a boolean")
    return value


def ensure_optional_string(name: str, value: Any) -> str | None:
    if value is None:
        return None
    return ensure_non_empty_string(name, value)


def ensure_float(name: str, value: Any, *, minimum: float | None = None, maximum: float | None = None) -> float:
    ensure(isinstance(value, (int, float)) and not isinstance(value, bool), f"{name} must be numeric")
    normalized = float(value)
    ensure(isfinite(normalized), f"{name} must be finite")
    if minimum is not None:
        ensure(normalized >= minimum, f"{name} must be >= {minimum}")
    if maximum is not None:
        ensure(normalized <= maximum, f"{name} must be <= {maximum}")
    return normalized


def ensure_int(name: str, value: Any, *, minimum: int | None = None) -> int:
    ensure(isinstance(value, int) and not isinstance(value, bool), f"{name} must be an integer")
    if minimum is not None:
        ensure(value >= minimum, f"{name} must be >= {minimum}")
    return value


def ensure_choice(name: str, value: Any, choices: Sequence[str]) -> str:
    normalized = ensure_non_empty_string(name, value)
    ensure(normalized in choices, f"{name} must be one of {list(choices)}")
    return normalized


def ensure_ratio_triplet(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    total = round(train_ratio + val_ratio + test_ratio, 6)
    ensure(abs(total - 1.0) < 1e-6, "split ratios must sum to 1.0")
