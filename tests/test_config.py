"""Behavioral tests for YAML configuration."""

from pathlib import Path

import pytest

from oai_lens.config import load_config


def test_load_config_resolves_environment_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A named environment key is resolved only when used."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "target:\n  base_url: http://example.test/v1\n  model: demo\n  api_key_env: TEST_KEY\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_KEY", "secret")

    config = load_config(config_path)

    assert config.target.resolved_api_key() == "secret"
    assert "secret" not in repr(config)


def test_load_config_rejects_unknown_fields(tmp_path: Path) -> None:
    """Typos cannot silently change which contracts are exercised."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "target:\n  base_url: http://example.test/v1\n  model: demo\nunknown: true\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        load_config(config_path)


def test_load_config_separates_capture_from_target_model(tmp_path: Path) -> None:
    """Reference capture defaults to API-key auth and has an independent model."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "target:\n"
        "  base_url: http://example.test/v1\n"
        "  model: candidate-model\n"
        "capture:\n"
        "  model: reference-model\n",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.target.model == "candidate-model"
    assert config.capture is not None
    assert config.capture.auth == "api_key"
    assert config.capture.model == "reference-model"
    assert config.capture.service_tier == "flex"


@pytest.mark.parametrize("auth", ["auto", "codex_oauth"])
def test_load_config_rejects_legacy_capture_auth(tmp_path: Path, auth: str) -> None:
    """Legacy auth modes must not silently select another capture backend."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "target:\n"
        "  base_url: http://example.test/v1\n"
        "  model: candidate-model\n"
        "capture:\n"
        f"  auth: {auth}\n"
        "  model: reference-model\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"capture\.auth"):
        load_config(config_path)
