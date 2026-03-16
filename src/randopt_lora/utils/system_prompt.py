from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from randopt_lora.utils.logging import get_logger
from randopt_lora.utils.paths import resolve_path

LOGGER = get_logger(__name__)

MOCK_SYSTEM_PROMPT = """你是一个生图提示词优化助手。请严格输出 JSON，且只包含 prompt 与 negative_prompt 两个字段。"""


@dataclass
class SystemPromptResolution:
    path: str
    text: str
    is_mock: bool
    message: str

    def to_dict(self) -> dict[str, str | bool]:
        return {
            "path": self.path,
            "text": self.text,
            "is_mock": self.is_mock,
            "message": self.message,
        }


def load_system_prompt(path: str | Path) -> SystemPromptResolution:
    resolved_path = resolve_path(path)
    if resolved_path.exists():
        text = resolved_path.read_text(encoding="utf-8").strip()
        message = f"Loaded system prompt from {resolved_path}"
        LOGGER.info(message)
        return SystemPromptResolution(
            path=str(resolved_path),
            text=text or MOCK_SYSTEM_PROMPT,
            is_mock=not bool(text),
            message=message if text else f"System prompt file was empty at {resolved_path}; using placeholder.",
        )

    message = f"System prompt file not found at {resolved_path}; using placeholder prompt."
    LOGGER.warning(message)
    return SystemPromptResolution(
        path=str(resolved_path),
        text=MOCK_SYSTEM_PROMPT,
        is_mock=True,
        message=message,
    )
