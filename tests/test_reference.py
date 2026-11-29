"""Behavioral tests for immutable reference snapshots."""

import json
from pathlib import Path

import pytest

from oai_lens.reference import load_reference, write_reference
from oai_lens.runner import ProbeResult, RunReport


def _report(status: str = "pass") -> RunReport:
    return RunReport(
        version=1,
        generated_at="2026-08-09T00:00:00+00:00",
        target={"base_url": "https://api.openai.com/v1", "model": "example"},
        reference=None,
        results=[
            ProbeResult(
                name="responses.core.simple_text",
                suite="responses",
                status=status,  # type: ignore[arg-type]
                observation={"id": "<id>"} if status == "pass" else None,
            )
        ],
    )


def test_reference_is_created_once_and_loadable(tmp_path: Path) -> None:
    """Capture writes normalized observations but never mutates a snapshot."""
    path = tmp_path / "reference.json"

    write_reference(path, _report())

    assert load_reference(path)["observations"] == {"responses.core.simple_text": {"id": "<id>"}}
    with pytest.raises(ValueError, match="immutable"):
        write_reference(path, _report())


def test_translated_reference_is_not_a_native_baseline(tmp_path: Path) -> None:
    """A snapshot from another protocol cannot silently influence a comparison."""
    path = tmp_path / "translated.json"
    path.write_text('{"format_version": 1, "profile": "codex_translated"}', encoding="utf-8")

    with pytest.raises(ValueError, match="openai_api"):
        load_reference(path)


def test_failed_capture_does_not_create_reference(tmp_path: Path) -> None:
    """A partial OpenAI run cannot become the comparison baseline."""
    path = tmp_path / "reference.json"

    with pytest.raises(ValueError, match="unsuccessful probes"):
        write_reference(path, _report("fail"))

    assert not path.exists()


def test_reference_output_contains_no_credentials(tmp_path: Path) -> None:
    """The schema records provider observations, not authentication state."""
    path = tmp_path / "reference.json"
    write_reference(path, _report())

    document = json.loads(path.read_text(encoding="utf-8"))

    assert "api_key" not in json.dumps(document)


def test_reference_directory_write_error_is_actionable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unwritable output parent is reported without leaking a traceback."""
    path = tmp_path / "missing" / "reference.json"

    def deny_mkdir(_path: Path, **_kwargs: object) -> None:
        raise PermissionError(13, "Permission denied", str(path.parent))

    monkeypatch.setattr(Path, "mkdir", deny_mkdir)

    with pytest.raises(ValueError, match=r"cannot write reference.*Permission denied"):
        write_reference(path, _report())
