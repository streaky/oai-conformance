"""Deterministically normalize protocol observations."""

from __future__ import annotations

import re
from typing import Any

_ID_KEYS = {
    "call_id",
    "id",
    "item_id",
    "prompt_cache_key",
    "response_id",
    "safety_identifier",
}
_TIME_KEYS = {"created_at", "completed_at", "created", "timestamp"}
_ID_PATTERN = re.compile(r"^(?:resp|chatcmpl|call|msg|item|fc)_[A-Za-z0-9_-]+$")


def normalize(value: Any) -> Any:  # noqa: ANN401 - JSON-like recursive input is intentionally open
    """Replace nondeterministic fields while retaining observable structure."""
    if isinstance(value, dict):
        normalized: dict[str, Any] = {}
        for key in sorted(value):
            item = value[key]
            if key in _ID_KEYS and isinstance(item, str):
                normalized[key] = f"<{key}>"
            elif key in _TIME_KEYS and isinstance(item, int | float):
                normalized[key] = "<timestamp>"
            else:
                normalized[key] = normalize(item)
        return normalized
    if isinstance(value, list):
        return [normalize(item) for item in value]
    if isinstance(value, str) and _ID_PATTERN.fullmatch(value):
        return "<id>"
    return value
