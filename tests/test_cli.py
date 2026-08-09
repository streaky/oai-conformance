"""Behavioral tests for capture command configuration."""

from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from oai_lens.cli import execute
from oai_lens.runner import RunReport

if TYPE_CHECKING:
    from oai_lens.config import AppConfig


def test_capture_uses_configured_auth_and_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Capture reads its auth method and model from YAML rather than CLI flags."""
    config_path = tmp_path / "config.yaml"
    output_path = tmp_path / "reference.json"
    config_path.write_text(
        "target:\n"
        "  base_url: http://candidate.test/v1\n"
        "  model: candidate-model\n"
        "capture:\n"
        "  auth: api_key\n"
        "  model: reference-model\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
    observed: dict[str, object] = {}

    def fake_run(config: object, **kwargs: object) -> RunReport:
        observed["config"] = config
        observed["headers"] = kwargs.get("default_headers")
        return RunReport(
            version=1,
            generated_at="2026-08-09T00:00:00+00:00",
            target={"base_url": "https://api.openai.com/v1", "model": "reference-model"},
            reference=None,
            results=[],
        )

    monkeypatch.setattr("oai_lens.cli.run", fake_run)
    monkeypatch.setattr("oai_lens.cli.write_reference", lambda _path, _report: None)

    exit_code = execute(["--config", str(config_path), "capture", "--output", str(output_path)])

    captured = cast("AppConfig", observed["config"])
    assert exit_code == 0
    assert captured.target.model == "reference-model"
    assert captured.target.base_url == "https://api.openai.com/v1"
    assert observed["headers"] is None
