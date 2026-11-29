"""Read and create immutable normalized reference sets."""

from __future__ import annotations

import json
import tempfile
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from oai_lens.runner import RunReport


def load_reference(path: Path) -> dict[str, Any]:
    """Load a reference JSON document."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot load reference {path}: {error}") from error
    if not isinstance(value, dict) or value.get("format_version") != 1:
        raise ValueError(f"unsupported reference format in {path}")
    if value.get("profile") != "openai_api":
        raise ValueError(f"expected an openai_api reference in {path}")
    return value


def prepare_reference_path(path: Path) -> None:
    """Create and verify a writable parent before any capture API calls."""
    if path.exists():
        raise ValueError(f"reference path already exists and is immutable: {path}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=path.parent):
            pass
    except OSError as error:
        raise ValueError(f"cannot write reference {path}: {error}") from error


def write_reference(path: Path, report: RunReport) -> None:
    """Create a reference set without ever replacing an existing snapshot."""
    prepare_reference_path(path)
    failed = [result.name for result in report.results if result.status != "pass"]
    if failed:
        raise ValueError(f"cannot capture incomplete reference; unsuccessful probes: {failed}")
    document = {
        "format_version": 1,
        "captured_at": report.generated_at,
        "provider": "OpenAI",
        "profile": report.profile,
        "model": report.target["model"],
        "observations": {
            result.name: result.observation
            for result in report.results
            if result.observation is not None
        },
    }
    try:
        path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError as error:
        raise ValueError(f"cannot write reference {path}: {error}") from error
