"""Human-readable and machine-readable report rendering."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from oai_lens.runner import RunReport


def render_text(report: RunReport) -> str:
    """Render compact per-suite counts and failure details."""
    groups: dict[str, dict[str, int]] = defaultdict(lambda: {"pass": 0, "fail": 0})
    for result in report.results:
        groups[result.suite][result.status] += 1
    lines = [
        "OAI Lens",
        "",
        f"Target: {report.target['base_url']}",
        f"Model: {report.target['model']}",
        "",
    ]
    for suite, counts in groups.items():
        total = sum(counts.values())
        status = "FAIL" if counts["fail"] else "PASS"
        lines.append(
            f"{suite.replace('_', ' ').title():24} {counts['pass']:2} / {total:2}   {status}"
        )
    failures = [result for result in report.results if result.status == "fail"]
    if failures:
        lines.extend(["", "Failures:"])
        for result in failures:
            lines.extend(["", result.name, f"  {result.error}"])
    return "\n".join(lines)


def write_json(report: RunReport, path: Path) -> None:
    """Write a stable machine-readable report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.as_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
