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
    assert captured.target.service_tier == "flex"
    assert observed["headers"] is None


def test_oauth_capture_automatically_translates_full_openai_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Subscription capture runs the universal corpus through the translator."""
    config_path = tmp_path / "config.yaml"
    output_path = tmp_path / "reference.json"
    config_path.write_text(
        "target:\n"
        "  base_url: http://candidate.test/v1\n"
        "  model: candidate-model\n"
        "capture:\n"
        "  auth: codex_oauth\n"
        "  model: reference-model\n",
        encoding="utf-8",
    )
    observed: dict[str, object] = {}

    class FakeOpenAI:
        def __init__(self, **kwargs: object) -> None:
            observed["upstream"] = kwargs

        def close(self) -> None:
            observed["closed"] = True

    class FakeTransport:
        def __init__(self, upstream: object) -> None:
            observed["transport_upstream"] = upstream

    def fake_run(config: object, **kwargs: object) -> RunReport:
        observed["config"] = config
        observed["run"] = kwargs
        return RunReport(
            version=1,
            generated_at="2026-08-09T00:00:00+00:00",
            target={"base_url": "https://api.openai.com/v1", "model": "reference-model"},
            reference=None,
            results=[],
            profile=str(kwargs["profile"]),
        )

    monkeypatch.setattr(
        "oai_lens.cli._capture_auth",
        lambda _mode: ("https://chatgpt.com/backend-api/codex", "token", {"Account": "id"}),
    )
    monkeypatch.setattr("oai_lens.cli.OpenAI", FakeOpenAI)
    monkeypatch.setattr("oai_lens.cli.CodexTransport", FakeTransport)
    monkeypatch.setattr("oai_lens.cli.run", fake_run)
    monkeypatch.setattr("oai_lens.cli.write_reference", lambda _path, _report: None)

    exit_code = execute(["--config", str(config_path), "capture", "--output", str(output_path)])

    captured = cast("AppConfig", observed["config"])
    run_options = cast("dict[str, object]", observed["run"])
    assert exit_code == 0
    assert captured.target.base_url == "https://api.openai.com/v1"
    assert run_options["profile"] == "codex_translated"
    assert run_options["transport"] is not None
    assert observed["closed"] is True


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
        "  auth: codex_oauth\n"
        "  model: reference-model\n",
        encoding="utf-8",
    )
    auth_called = False

    def reject_output(_path: Path) -> None:
        message = "cannot write reference"
        raise ValueError(message)

    def observe_auth(_mode: str) -> tuple[str, str, None]:
        nonlocal auth_called
        auth_called = True
        return "unused", "unused", None

    monkeypatch.setattr("oai_lens.cli.prepare_reference_path", reject_output)
    monkeypatch.setattr("oai_lens.cli._capture_auth", observe_auth)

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
