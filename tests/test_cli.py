"""Behavioral tests for capture command configuration."""

from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from oai_lens.cli import execute
from oai_lens.runner import RunReport

if TYPE_CHECKING:
    from oai_lens.config import AppConfig


def test_capture_uses_public_api_and_configured_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Capture uses the public API key and the YAML capture model."""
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

    def fake_run(config: object) -> RunReport:
        observed["config"] = config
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
    assert captured.target.service_tier == "flex"
    assert captured.target.resolved_api_key() == "test-api-key"


def test_capture_requires_openai_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Capture fails before running if only candidate credentials exist."""
    config_path = tmp_path / "config.yaml"
    output_path = tmp_path / "reference.json"
    config_path.write_text(
        "target:\n"
        "  base_url: http://candidate.test/v1\n"
        "  model: candidate-model\n"
        "  api_key: candidate-key\n"
        "capture:\n"
        "  model: reference-model\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def fail_run(_config: object) -> RunReport:
        pytest.fail("capture ran without OPENAI_API_KEY")

    monkeypatch.setattr("oai_lens.cli.run", fail_run)

    exit_code = execute(["--config", str(config_path), "capture", "--output", str(output_path)])

    assert exit_code == 2
    assert "OPENAI_API_KEY is required" in capsys.readouterr().err
    assert not output_path.exists()


def test_capture_checks_output_before_authentication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unwritable destination fails before credentials or API work begins."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "target:\n"
        "  base_url: http://candidate.test/v1\n"
        "  model: candidate-model\n"
        "capture:\n"
        "  model: reference-model\n",
        encoding="utf-8",
    )
    auth_called = False

    def reject_output(_path: Path) -> None:
        message = "cannot write reference"
        raise ValueError(message)

    def observe_auth() -> str:
        nonlocal auth_called
        auth_called = True
        return "unused"

    monkeypatch.setattr("oai_lens.cli.prepare_reference_path", reject_output)
    monkeypatch.setattr("oai_lens.cli._capture_api_key", observe_auth)

    exit_code = execute(
        [
            "--config",
            str(config_path),
            "capture",
            "--output",
            str(tmp_path / "unwritable" / "reference.json"),
        ]
    )

    assert exit_code == 2
    assert not auth_called
