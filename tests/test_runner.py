"""Behavioral tests for exhaustive probe execution and reporting."""

from pathlib import Path

import pytest

from oai_lens.config import AppConfig
from oai_lens.report import render_text, write_json
from oai_lens.runner import run
from oai_lens.suites.openai_api import Probe


def _config(tmp_path: Path) -> AppConfig:
    return AppConfig.model_validate(
        {
            "target": {"base_url": "http://example.test/v1", "model": "demo"},
            "output": {"report": tmp_path / "report.json"},
        }
    )


@pytest.mark.parametrize("with_progress", [False, True])
def test_run_executes_every_registered_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    with_progress: bool,
) -> None:
    """Failures in any suite are retained and make the report fail."""

    def fail_probe(_client: object, _config: AppConfig) -> dict[str, object]:
        message = "observable mismatch"
        raise AssertionError(message)

    probes = (
        Probe("responses.failure", "responses", fail_probe),
        Probe("vision.pass", "vision", lambda _client, _config: {"matched": True}),
    )
    monkeypatch.setattr("oai_lens.runner.PROBES", probes)

    messages: list[str] = []
    ticks = iter((0.0, 1.2, 2.0, 2.3) if with_progress else ())
    monkeypatch.setattr("oai_lens.runner.monotonic", lambda: next(ticks))
    config = _config(tmp_path)
    report = run(config, progress=messages.append) if with_progress else run(config)

    if with_progress:
        assert messages == [
            "[1/2] responses.failure: running",
            "[1/2] responses.failure: fail (1.2s)",
            "[2/2] vision.pass: running",
            "[2/2] vision.pass: pass (0.3s)",
        ]
    output = capsys.readouterr()
    assert not output.out
    assert not output.err

    assert [result.status for result in report.results] == ["fail", "pass"]
    assert report.failed
    rendered = render_text(report)
    assert "observable mismatch" in rendered
    assert "Vision" in rendered


def test_json_report_is_machine_readable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A passing observation is retained in the report artifact."""
    probe = Probe(
        "responses.pass",
        "responses",
        lambda _client, _config: {"status": "completed"},
    )
    monkeypatch.setattr("oai_lens.runner.PROBES", (probe,))
    config = _config(tmp_path)

    report = run(config)
    write_json(report, config.output.report)

    assert config.output.report.exists()
    assert '"status": "pass"' in config.output.report.read_text(encoding="utf-8")


def test_run_contains_unexpected_sdk_stream_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Malformed stream state fails one probe without aborting the remaining corpus."""

    def malformed_stream(_client: object, _config: AppConfig) -> dict[str, object]:
        message = "'NoneType' object has no attribute 'append'"
        raise AttributeError(message)

    probes = (
        Probe("responses.streaming.malformed", "streaming", malformed_stream),
        Probe("chat.still.runs", "chat", lambda _client, _config: {"completed": True}),
    )
    monkeypatch.setattr("oai_lens.runner.PROBES", probes)

    report = run(_config(tmp_path))

    assert [result.status for result in report.results] == ["fail", "pass"]
    assert report.results[0].error == (
        "AttributeError: 'NoneType' object has no attribute 'append'"
    )
