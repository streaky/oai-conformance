"""Behavioral tests for candidate and capture commands."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

import pytest

from oai_lens.cli import execute
from oai_lens.runner import RunReport
from oai_lens.suites.openai_api import Probe

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from oai_lens.config import AppConfig


def test_capture_uses_public_api_and_configured_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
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

    def fake_run(config: object, *, progress: Callable[[str], None]) -> RunReport:
        progress("[1/1] example: running")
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
    output = capsys.readouterr()
    assert output.err == "[1/1] example: running\n"
    assert "example: running" not in output.out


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

    def fail_run(*_args: object, **_kwargs: object) -> RunReport:
        pytest.fail("capture ran without OPENAI_API_KEY")

    monkeypatch.setattr("oai_lens.cli.run", fail_run)

    exit_code = execute(["--config", str(config_path), "capture", "--output", str(output_path)])

    assert exit_code == 2
    assert "OPENAI_API_KEY is required" in capsys.readouterr().err
    assert not output_path.exists()


@pytest.mark.parametrize(
    ("capture_section", "expected_error"),
    [
        ("", "capture.model must be configured"),
        ("capture:\n  model: reference-model\n", "cannot write reference"),
    ],
)
def test_capture_checks_output_before_authentication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    capture_section: str,
    expected_error: str,
) -> None:
    """Capture model validation precedes output validation, which precedes auth."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "target:\n"
        "  base_url: http://candidate.test/v1\n"
        f"  model: candidate-model\n{capture_section}",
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
    assert capsys.readouterr().err == f"error: {expected_error}\n"
    assert not auth_called


def test_candidate_progress_keeps_json_stdout_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Candidate progress stays on stderr when stdout carries a JSON report."""
    config_path = tmp_path / "config.yaml"
    report_path = tmp_path / "report.json"
    config_path.write_text(
        "target:\n"
        "  base_url: http://candidate.test/v1\n"
        "  model: candidate-model\n"
        "output:\n"
        "  format: json\n"
        f"  report: {json.dumps(str(report_path))}\n",
        encoding="utf-8",
    )
    probe = Probe("responses.example", "responses", lambda _client, _config: {"ok": True})
    monkeypatch.setattr("oai_lens.runner.PROBES", (probe,))
    ticks = iter((0.0, 1.2))
    monkeypatch.setattr("oai_lens.runner.monotonic", lambda: next(ticks))

    assert execute(["--config", str(config_path), "test"]) == 0

    output = capsys.readouterr()
    assert json.loads(output.out)["results"][0]["status"] == "pass"
    assert output.err.splitlines() == [
        "[1/1] responses.example: running",
        "[1/1] responses.example: pass (1.2s)",
    ]
