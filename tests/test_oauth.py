"""Behavioral tests for Codex-managed OAuth credentials."""

import json
from pathlib import Path

import pytest

from oai_lens.oauth import load_codex_credentials


def test_load_codex_credentials_refreshes_and_reads_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OAuth capture delegates refresh to Codex and keeps tokens in memory only."""
    auth_path = tmp_path / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": "oauth-secret",
                    "refresh_token": "refresh-secret",
                    "account_id": "account-123",
                }
            }
        ),
        encoding="utf-8",
    )
    refreshed: list[str] = []
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setattr("oai_lens.oauth.shutil.which", lambda _name: "/usr/bin/codex")
    monkeypatch.setattr("oai_lens.oauth._refresh_codex_login", refreshed.append)

    credentials = load_codex_credentials()

    assert credentials.access_token.endswith("-secret")
    assert credentials.account_id == "account-123"
    assert refreshed == ["/usr/bin/codex"]


def test_load_codex_credentials_requires_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing Codex installation produces an actionable login error."""
    monkeypatch.setattr("oai_lens.oauth.shutil.which", lambda _name: None)

    with pytest.raises(ValueError, match="Codex CLI is required"):
        load_codex_credentials()
