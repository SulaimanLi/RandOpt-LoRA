from __future__ import annotations

from typing import Any


def render_data_report(stats: dict[str, Any]) -> str:
    lines = [
        f"total_samples: {stats['total_samples']}",
        f"split_sizes: {stats['split_sizes']}",
        f"keyword_display_mode_counts: {stats['keyword_display_mode_counts']}",
        f"difficulty_bucket_counts: {stats['difficulty_bucket_counts']}",
        f"average_keyword_count: {stats['average_keyword_count']}",
        f"average_carrier_count: {stats['average_carrier_count']}",
        f"average_clean_region_count: {stats['average_clean_region_count']}",
        f"low_confidence_rate: {stats['low_confidence_rate']}",
        f"system_prompt_is_mock: {stats['system_prompt_is_mock']}",
    ]
    return "\n".join(lines)
