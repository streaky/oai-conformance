"""Behavioral tests for standalone ChatGPT OAuth credentials."""

import base64
import json
import time
from pathlib import Path
from typing import Any

import pytest

from oai_lens.oauth import load_codex_credentials, login_codex


def _access_token(account_id: str = "account-123") -> str:
    payload = (
        base64.urlsafe_b64encode(
            json.dumps({"https://api.openai.com/auth": {"chatgpt_account_id": account_id}}).encode()
        )
        .rstrip(b"=")
        .decode()
    )
    return f"header.{payload}.signature"


def test_load_codex_credentials_refreshes_expired_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expired stored credentials refresh without requiring Codex CLI."""
    auth_path = tmp_path / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "access_token": _access_token(),
                "refresh_token": "old-refresh",
                "account_id": "account-123",
                "expires_at": int(time.time()) - 1,
            }
        ),
        encoding="utf-8",
    )
    observed: dict[str, str] = {}

    def fake_request(data: dict[str, str]) -> dict[str, Any]:
        observed.update(data)
        return {
            "access_token": _access_token(),
            "refresh_token": "new-refresh",
            "expires_in": 3600,
        }

    monkeypatch.setenv("OAI_LENS_AUTH_FILE", str(auth_path))
    monkeypatch.setattr("oai_lens.oauth._token_request", fake_request)

    credentials = load_codex_credentials()

    assert credentials.refresh_token == "new-refresh"
    assert observed["grant_type"] == "refresh_token"
    assert json.loads(auth_path.read_text())["refresh_token"] == "new-refresh"


def test_load_codex_credentials_requires_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing standalone credentials produce an actionable login command."""
    monkeypatch.setenv("OAI_LENS_AUTH_FILE", str(tmp_path / "missing.json"))

    with pytest.raises(ValueError, match="oai-lens login"):
        load_codex_credentials()


def test_login_accepts_pasted_callback_on_remote_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Login exchanges a pasted localhost callback and stores refreshable credentials."""
    auth_path = tmp_path / "auth.json"
    observed: dict[str, str] = {}

    def fake_input(_prompt: str) -> str:
        state = observed["state"]
        return f"http://localhost:1455/auth/callback?code=auth-code&state={state}"

    def fake_request(data: dict[str, str]) -> dict[str, Any]:
        observed.update(data)
        return {
            "access_token": _access_token(),
            "refresh_token": "refresh-secret",
            "expires_in": 3600,
        }

    original_urlencode = __import__("urllib.parse", fromlist=["urlencode"]).urlencode

    def recording_urlencode(values: dict[str, str]) -> str:
        observed["state"] = values["state"]
        return original_urlencode(values)

    monkeypatch.setenv("OAI_LENS_AUTH_FILE", str(auth_path))
    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr("oai_lens.oauth.urllib.parse.urlencode", recording_urlencode)
    monkeypatch.setattr("oai_lens.oauth._token_request", fake_request)

    credentials = login_codex(open_browser=False)

    assert credentials.account_id == "account-123"
    assert observed["code"] == "auth-code"
    assert observed["code_verifier"]
    assert auth_path.stat().st_mode & 0o777 == 0o600
